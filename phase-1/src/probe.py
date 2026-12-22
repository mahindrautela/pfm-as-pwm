"""Check one complete, mixed-precision production update per method, outside the sweep."""
import argparse
from itertools import islice
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from evaluate import validation_error
from model import METHODS, build, use_depth_one_conv
from training import (RECIPE, Transitions, dump, loader, optimizer_for, resolved,
                      restore, save, scheduler_for, train_batches)
from weights import resolve


def run(root, device, output):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cfg = resolved(RECIPE, root, "wave", device)
    dataset = Transitions(root, "wave")
    results = {}
    for method in METHODS:
        torch.manual_seed(0)
        model, _ = build("wave", method, "scratch", 0)
        if cfg["depth_one_conv"]:
            use_depth_one_conv(model)
        model.to(device)
        opt = optimizer_for(model, cfg)
        sched = scheduler_for(opt, cfg)
        batches = loader(dataset, 0, 1, cfg["microbatch"], device)
        row = train_batches(model, islice(batches, cfg["accumulation"]), cfg, opt, sched)
        assert row["examples"] == 64 and row["updates"] == 1
        print(method, cfg["precision"], row, flush=True)
        results[method] = row
        dump(output, dict(smoke=True, pde="wave", init="scratch", config=cfg, methods=results))
        del model, opt, sched


def check_reload(root, device, output, weights):
    """Replay the same validation and verify that optimizer updates can continue."""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(0)
    cfg = resolved(RECIPE, root, "wave", device)
    spec = dict(smoke=True, config=cfg, pde="wave", method="controlnet", init="pretrained")

    def create():
        model, _ = build("wave", "controlnet", "pretrained", 0, weights)
        if cfg["depth_one_conv"]:
            use_depth_one_conv(model)
        model.to(device)
        opt = optimizer_for(model, cfg)
        return model, opt, scheduler_for(opt, cfg)

    def update(net):
        batches = loader(Transitions(root, "wave"), 0, 1, cfg["microbatch"], device)
        return train_batches(net[0], islice(batches, cfg["accumulation"]), cfg, net[1], net[2])

    def validate(net):
        return validation_error(net[0], root, "wave", device, cfg["eval_batch"], cfg["precision"] == "bf16")

    net = create()
    first = update(net)
    with TemporaryDirectory() as tmp:
        ck = Path(tmp) / "test.pt"
        save(ck, spec, *net, [], None)
        before = validate(net)
        resumed = create()
        restore(ck, spec, *resumed)
        after = validate(resumed)
        assert math.isfinite(after) and math.isclose(before, after, rel_tol=1e-6)
        second = update(resumed)
        assert resumed[2].last_epoch == 2
        print("Validation before and after reload", before, after)
        dump(output, dict(**spec, first_update=first, repeated_batch_after_reload=second,
                          validation_trajectories=cfg["split_sizes"]["val"], rollout_steps=19,
                          validation_before_reload=before, validation_after_reload=after))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], required=True)
    p.add_argument("--data", type=Path, default=Path("data/4x/vary3"))
    p.add_argument("--output", type=Path)
    p.add_argument("--check-reload", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    args = p.parse_args()
    if args.check_reload:
        check_reload(args.data, args.device, args.output or Path("reports")/f"{args.device}-reload.json",
                     resolve(args.checkpoint, offline=True))
    else:
        run(args.data, args.device, args.output or Path("reports")/f"probe-{args.device}.json")
