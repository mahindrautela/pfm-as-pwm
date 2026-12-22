"""One-step training with epoch-boundary resume and closed-loop validation."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from data import load_split, fingerprint, load_stats, layout
from evaluate import evaluate, validation_error
from model import build, use_depth_one_conv
from weights import COMMIT, SHA256
import thermal

ROOT = Path(__file__).resolve().parent
RECIPE = json.loads((ROOT.parent / "config.json").read_text())
TRANSITIONS = 1024 * 19
UPDATES_PER_EPOCH = TRANSITIONS // 64
TOTAL = UPDATES_PER_EPOCH * RECIPE["epochs"]


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def code_digest():
    h = hashlib.sha256()
    for filename in ("weights.py", "model.py", "training.py", "data.py", "solver.py",
                     "evaluate.py", "sweep.py", "variation.py", "thermal.py"):
        h.update((ROOT / filename).read_bytes())
    return h.hexdigest()


class Transitions(Dataset):
    def __init__(self, root, pde):
        rows = load_split(root, pde, "train")
        stats = load_stats(root, pde)
        self.x = torch.from_numpy(rows["states"])
        self.mu = torch.tensor((rows["mu"] - stats["mu_mean"]) / stats["mu_std"],
                               dtype=torch.float32)
        self.mean = torch.tensor(stats["state_mean"])[:, None, None]
        self.std = torch.tensor(stats["state_std"])[:, None, None]

    def __len__(self):
        return len(self.x) * 19

    def __getitem__(self, index):
        i, t = divmod(index, 19)
        frames = (self.x[i, t:t+2] - self.mean) / self.std
        return frames[0], self.mu[i], frames[1]


def loader(dataset, seed, epoch, microbatch, device):
    # Reconstructible independent order for every epoch and both initializations.
    rng = torch.Generator().manual_seed(100000 * (seed + 1) + epoch)
    return DataLoader(dataset, batch_size=microbatch, shuffle=True, generator=rng,
                      pin_memory=device == "cuda", num_workers=0)


def optimizer_for(model, cfg):
    groups = {}
    norms = {id(p) for m in model.modules() if isinstance(m, nn.LayerNorm) for p in m.parameters()}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        native = name.startswith(("base.", "copy_blocks."))
        lr = cfg["native_lr" if native else "new_lr"]
        decay = 0. if name.endswith("bias") or id(p) in norms else cfg["weight_decay"]
        groups.setdefault((lr, decay), []).append(p)
    return torch.optim.AdamW([dict(params=ps, lr=lr, weight_decay=wd)
                              for (lr, wd), ps in groups.items()],
                             betas=tuple(cfg["betas"]), eps=cfg["eps"])


def multiplier(update, cfg):
    """One-based index of the update about to be taken."""
    warmup = cfg["warmup"]
    if update <= warmup:
        return update / warmup
    total = cfg["epochs"] * cfg.get("updates_per_epoch", UPDATES_PER_EPOCH)
    fraction = (min(update, total) - warmup) / (total - warmup)
    floor = cfg["min_lr_ratio"]
    return floor + (1 - floor) * (1 + math.cos(math.pi * fraction)) / 2


def scheduler_for(opt, cfg):
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda step: multiplier(step + 1, cfg))


def machine(device):
    if device == "cuda":
        name = torch.cuda.get_device_name()
        bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    else:
        caps = torch.cpu.get_capabilities()
        name = caps.get("cpu_name", platform.processor()) or platform.machine()
        bf16 = (caps.get("bf16", False) or caps.get("avx512_bf16", False)
                or caps.get("amx_bf16", False)) if device == "cpu" else True
    if bf16:
        # Availability of autocast alone does not guarantee BF16 kernels.
        try:
            z = torch.ones((2, 2), device=device)
            with torch.autocast(device, dtype=torch.bfloat16):
                bf16 = (z @ z).dtype == torch.bfloat16
        except (RuntimeError, TypeError):
            bf16 = False
    return dict(device=device, hardware=name, precision="bf16" if bf16 else "fp32",
                torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                threads=torch.get_num_threads())


def budget(recipe, epochs, trajectories=1024):
    """Scale the schedule to the number of full batches actually trained."""
    if type(epochs) is not int or not 1 <= epochs <= 50:
        raise ValueError("Expected 1 to 50 epochs")
    updates, remainder = divmod(trajectories * 19, recipe["effective_batch"])
    if not updates or remainder:
        raise ValueError("Training split must yield full effective batches")
    return dict(recipe, epochs=epochs, warmup=max(1, round(0.05 * epochs * updates)))


def resolved(recipe, root, pde, device):
    shape = layout(root, pde)
    trajectories = shape["split_sizes"]["train"]
    expected = budget(RECIPE, recipe.get("epochs"), trajectories)
    if set(recipe) != set(expected) or any(recipe[k] != expected[k] for k in expected
                                          if k not in ("microbatch", "eval_batch")):
        raise ValueError("Unexpected changes to the matched training recipe")
    b = recipe["microbatch"]
    if type(b) is not int or b <= 0 or 64 % b or not isinstance(recipe["eval_batch"], int) or recipe["eval_batch"] < 1:
        raise ValueError("microbatch must divide 64 and eval_batch must be positive")
    return dict(**recipe, **shape, **machine(device), accumulation=64 // b, code=code_digest(),
                updates_per_epoch=trajectories * 19 // 64,
                fingerprint=fingerprint(root, pde), stats=load_stats(root, pde),
                upstream=COMMIT, paired_fm_sha256=SHA256,
                depth_one_conv=device == "mps",
                flop_coverage="3x forward dense, attention and convolution MACs at 2 FLOPs/MAC. "
                              "Excludes normalization, activations, softmax, optimizer and data. "
                              "Approximates backward including frozen runs.",
                memory_measure={"cuda": "peak allocated", "mps": "sampled allocated lower bound",
                                "cpu": "GPU unavailable"}[device])


def flops_per_example(model):
    """Analytical estimate for the pinned Ti implementation at 128x128, AR(1)."""
    d, n = 256, 256
    fields = model.channels + 3 * (model.method == "fields")
    kernel = 9 if next(model.parameters()).device.type == "mps" else 27
    conv = 128**2 * fields * (3*8 + kernel*8*8)
    tokenizer = n * (fields * 4096*d + 2*(fields+1)*d*d + 2*fields*d)
    # 3 spatial axes use Q,K,V,O. Only H and W compute nontrivial attention.
    blocks = 4 * n * (12*d*d + 2*(16+16)*d + 2*1024*d)
    decoder = n*d*model.base.decoder.max_out_ch
    extra = 0 if model.method == "fields" else 3*128 + 128*d
    if model.method == "controlnet":
        extra += blocks + 4*n*d*d
    elif model.method == "adaln":
        extra += 8*2*d*d
    elif model.method == "additive":
        extra += d*d
    return 6 * (conv + tokenizer + blocks + decoder + extra)


def rng_state(device):
    # Store NumPy's uint32 state as a list to allow weights_only=True on reload.
    name, keys, *tail = np.random.get_state()
    result = dict(python=random.getstate(), numpy=(name, keys.tolist(), *tail),
                  cpu=torch.get_rng_state())
    if device != "cpu":
        result[device] = getattr(torch, device).get_rng_state()
    return result


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if device != "cpu":
        getattr(torch, device).set_rng_state(state[device])


def save(path, spec, model, opt, scheduler, history, best_epoch):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(dict(spec=spec, history=history, best_epoch=best_epoch, model=model.state_dict(),
                    optimizer=opt.state_dict(), scheduler=scheduler.state_dict(),
                    rng=rng_state(spec["config"]["device"])), tmp)
    tmp.replace(path)


def restore(path, spec, model, opt=None, scheduler=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if spec != state["spec"]:
        raise ValueError(f"Resume configuration mismatch at {path}")
    model.load_state_dict(state["model"], strict=True)
    if opt is not None:
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        restore_rng(state["rng"], spec["config"]["device"])
    return state["history"], state["best_epoch"]


def synchronize(device):
    if device != "cpu":
        getattr(torch, device).synchronize()


def train_batches(model, batches, cfg, opt, scheduler):
    device = cfg["device"]
    model.train()
    opt.zero_grad(set_to_none=True)
    loss_sum = torch.zeros((), device=device)
    n = updates = 0
    peak = None
    synchronize(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if device != "cpu":
        timer = getattr(torch, device).Event
        start, end = timer(enable_timing=True), timer(enable_timing=True)
        start.record()
    begin = time.perf_counter()
    paused_at_start = thermal.pause_seconds()
    for i, batch in enumerate(batches, start=1):
        thermal.checkpoint()
        x, mu, y = (v.to(device, non_blocking=device == "cuda") for v in batch)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=cfg["precision"] == "bf16"):
            pred = model.step(x, mu)
        loss = (pred.float() - y.float()).square().mean()
        if device == "mps":
            peak = max(peak or 0, torch.mps.current_allocated_memory())
        (loss / cfg["accumulation"]).backward()
        loss_sum += loss.detach() * len(y)
        n += len(y)
        if i % cfg["accumulation"] == 0:
            norm = nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            if not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite gradient norm")
            opt.step()
            scheduler.step()
            opt.zero_grad(set_to_none=True)
            updates += 1
    if device != "cpu":
        end.record()
    synchronize(device)
    paused = thermal.pause_seconds() - paused_at_start
    seconds = time.perf_counter() - begin - paused
    if device == "cuda":
        peak = torch.cuda.max_memory_allocated()
    if n != updates * cfg["effective_batch"]:
        raise RuntimeError("Partial accumulation at end of training batches")
    if not torch.isfinite(loss_sum):
        raise FloatingPointError("Nonfinite epoch loss")
    return dict(train_loss=loss_sum.item()/n, seconds=seconds, peak_bytes=peak,
                thermal_pause_seconds=paused,
                gpu_seconds=start.elapsed_time(end)/1000 - paused if device != "cpu" else None,
                updates=updates, examples=n, flops=n*flops_per_example(model))


def train_epoch(model, batches, cfg, opt, scheduler):
    row = train_batches(model, batches, cfg, opt, scheduler)
    updates = cfg.get("updates_per_epoch", UPDATES_PER_EPOCH)
    if row["examples"] != updates*cfg["effective_batch"] or row["updates"] != updates:
        raise RuntimeError(f"Incorrect epoch budget {row}")
    return row


def record_epoch(history, row, error):
    previous = history[-1] if history else {}
    for key in ("seconds", "gpu_seconds", "updates", "examples", "flops"):
        if row[key] is not None:
            row[key] += previous.get(key, 0)
    if row["peak_bytes"] is not None:
        row["peak_bytes"] = max(previous.get("peak_bytes", 0), row["peak_bytes"])
    row.update(epoch=len(history)+1, transitions_per_sec=row["examples"]/row["seconds"],
               val_error=error if math.isfinite(error) else None,
               nonfinite_validation=not math.isfinite(error))
    history.append(row)


def run_one(job, cfg, root, output, checkpoint, resume=False):
    """Commit each completed epoch. An interrupted epoch is replayed from its start."""
    path = Path(output) / job["run_id"]
    path.mkdir(exist_ok=True, parents=True)
    spec = dict(**job, config=cfg)
    metadata = path / "config.json"
    if metadata.exists():
        if not resume:
            raise FileExistsError(f"Use --resume or a new output directory for {path}")
        if json.loads(metadata.read_text(encoding="utf-8")) != spec:
            raise ValueError(f"Resume configuration mismatch at {path}. Use a versioned --output.")
        if (path / "summary.json").exists():
            summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
            if summary["complete"]:
                if any(summary[k] != v for k, v in spec.items()):
                    raise ValueError("Saved summary differs from the requested job")
                from audit import audit
                audit(summary, path)
                print("Reusing", job["run_id"], flush=True)
                return
    else:
        if any(path.iterdir()):
            raise ValueError(f"Unrecognized run directory {path}")
        dump(metadata, spec)
    last, best = path / "last.pt", path / "best.pt"
    device, seed, pde = cfg["device"], job["seed"], job["pde"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model, weights = build(pde, job["method"], job["init"], seed, checkpoint, job["frozen"])
    if cfg.get("depth_one_conv"):
        use_depth_one_conv(model)
    model.to(device)
    spec.update(weights=weights, counts=model.counts())
    dump(path / "model.json", dict(weights=weights, counts=model.counts()))
    print(job["run_id"], model.counts(), flush=True)
    opt = optimizer_for(model, cfg)
    scheduler = scheduler_for(opt, cfg)
    history, best_epoch = [], None
    if last.exists():
        history, best_epoch = restore(last, spec, model, opt, scheduler)
        if scheduler.last_epoch != len(history) * cfg.get("updates_per_epoch", UPDATES_PER_EPOCH):
            raise ValueError("Checkpoint update count mismatch")
    dataset = Transitions(root, pde)
    if len(dataset) != cfg.get("updates_per_epoch", UPDATES_PER_EPOCH)*cfg["effective_batch"]:
        raise ValueError("Training trajectories disagree with the resolved schedule")
    bf16 = cfg["precision"] == "bf16"
    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        batches = loader(dataset, seed, epoch, cfg["microbatch"], device)
        try:
            row = train_epoch(model, batches, cfg, opt, scheduler)
        except FloatingPointError as exc:
            dump(path / "summary.json", dict(**spec, complete=False, history=history,
                                             error=f"Nonfinite training at epoch {epoch}: {exc}"))
            return
        error = validation_error(model, root, pde, device, cfg["eval_batch"], bf16)
        record_epoch(history, row, error)
        if math.isfinite(error) and (best_epoch is None or error < history[best_epoch-1]["val_error"]):
            best_epoch = epoch
            save(best, spec, model, opt, scheduler, history, best_epoch)
        save(last, spec, model, opt, scheduler, history, best_epoch)
        dump(path / "history.json", history)
        print(job["run_id"], epoch, "validation", error, "best epoch", best_epoch,
              "training seconds", round(row["seconds"], 2), flush=True)

    if best_epoch is None:
        dump(path / "summary.json", dict(**spec, complete=False, history=history,
                                         error="All validation rollouts nonfinite"))
        return
    selected, selected_epoch = restore(best, spec, model)
    if selected_epoch != best_epoch or selected != history[:best_epoch]:
        raise ValueError("Selected checkpoint inconsistent with history")
    metrics = evaluate(model, root, pde, device, cfg["eval_batch"], path, bf16)
    dump(path / "summary.json", dict(**spec, complete=True, history=history,
                                     best_epoch=best_epoch, metrics=metrics))
    print(job["run_id"], "complete", flush=True)
