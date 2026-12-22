"""Short, deterministic overfit and rollout checks. Never produces a sweep summary."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from data import PDES, fingerprint, load_split, load_stats
from evaluate import predict
from model import build, METHODS
from training import (RECIPE, Transitions, dump, optimizer_for, restore, save, scheduler_for,
                      flops_per_example)
from weights import resolve


def digest_new(model):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if not name.startswith(("base.", "copy_blocks.")):
            h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def smoke_case(root, pde, method, init, weights, device, path, steps=6):
    model, provenance = build(pde, method, init, 0, weights)
    added = digest_new(model)
    # Turn off dropout so a change in the tiny batch loss measures weight updates.
    model.to(device).eval()
    opt = optimizer_for(model, RECIPE)
    sched = scheduler_for(opt, RECIPE)
    # ID 5 is a mixed corner, unlike the all-low and all-high settings.
    x, mu, y = [v[None].to(device) for v in Transitions(root, pde)[5*19]]
    with torch.no_grad():
        if method != "fields":
            torch.testing.assert_close(model.step(x, mu), model(x), rtol=0, atol=0)
    losses = []
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = (model.step(x, mu) - y).square().mean()
        losses.append(loss.item())
        loss.backward()
        if method != "fields" and i < 2:
            assert all(p.weight.grad.abs().max() > 0 for p in model.projections)
            assert bool(model.encoder[0].weight.grad.abs().max() > 0) == bool(i)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        sched.step()
    with torch.no_grad():
        one = model.step(x, mu)
        losses.append((one - y).square().mean().item())
        delta = (one - model.step(x, mu[:, [1, 0, 2]])).abs().max().item()
    assert delta > 0 and losses[-1] < losses[0], (pde, method, init, delta, losses)
    spec = dict(smoke=True, pde=pde, method=method, init=init,
                config=dict(device=device, fingerprint=fingerprint(root, pde), **RECIPE))
    save(path, spec, model, opt, sched, [], None)
    rows = load_split(root, pde, "train")
    states, physical_mu = rows["states"][5:6].copy(), rows["mu"][5:6]
    stats = load_stats(root, pde)
    pred = predict(model, states, physical_mu, stats, device, 1)
    assert np.isfinite(pred).all() and pred.shape == states[:, 1:].shape
    # Restore into a fresh instance and poison every unavailable future frame.
    del model, opt, sched
    other, _ = build(pde, method, init, 0, weights)
    other.to(device).eval()
    fresh_opt = optimizer_for(other, RECIPE)
    fresh_sched = scheduler_for(fresh_opt, RECIPE)
    restore(path, spec, other, fresh_opt, fresh_sched)
    assert fresh_sched.last_epoch == steps and fresh_opt.state
    states[:, 1:] = np.nan
    replay = predict(other, states, physical_mu, stats, device, 1)
    np.testing.assert_array_equal(pred, replay)
    return dict(pde=pde, method=method, init=init, counts=other.counts(),
                updates=steps, examples=steps, initial_new_sha256=added,
                losses=losses, swap_max_abs=delta, rollout_frames=pred.shape[1],
                reload_and_future_invariance=True, weights=provenance,
                estimated_flops_per_transition=flops_per_example(other))


def run(root, device, output, checkpoint, scratch_only=False):
    records = []
    result = dict(smoke=True, complete=False, training_evidence=False,
                  device=device, precision="fp32", dropout=False, cases=records)
    dump(output, result)
    with TemporaryDirectory() as tmp:
        for pde in PDES:
            for method in METHODS:
                for init in (["scratch"] if scratch_only else ["scratch", "pretrained"]):
                    row = smoke_case(root, pde, method, init, checkpoint, device, Path(tmp)/"smoke.pt")
                    if init == "pretrained":
                        for key in ("initial_new_sha256", "updates", "examples", "counts"):
                            assert records[-1][key] == row[key], key
                    records.append(row)
                    print(pde, method, init, row["counts"], row["losses"][0], "->",
                          row["losses"][-1], flush=True)
                    dump(output, result)
    result["complete"] = not scratch_only
    dump(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/4x/vary3"))
    parser.add_argument("--device", choices=["cuda", "cpu", "mps"], default="cpu")
    parser.add_argument("--output", type=Path, default=Path("reports/smoke.json"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weights-dir", type=Path, default=Path("deps"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--scratch-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(0)
    checkpoint = None if args.scratch_only else resolve(args.checkpoint, args.weights_dir, args.offline)
    run(args.data, args.device, args.output, checkpoint, args.scratch_only)
