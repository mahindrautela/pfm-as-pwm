"""Free-running, physical-unit evaluation of a MORPH pair or persistence."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from matplotlib import rc_context
from matplotlib.figure import Figure

from data import SPLITS, fingerprint, load_split, load_stats
from solver import invariants
import thermal

PARAMS = {"advdiff": ("vx", "vy", "D"), "wave": ("cx", "cy", "gamma"),
          "ch": ("a", "b", "kappa")}
STEPS = (1, 5, 10, 19)
DIVERGENCE = 10.0  # Diagnostic flag only. Keep every trajectory in averages.


def wave_figure(low, high, path):
    """Two damping coefficients applied to IC 20, displacement shown in physical units."""
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    fig = Figure(figsize=(6.72, 3.4))
    grid = fig.add_gridspec(3, 5, width_ratios=[1, 1, 1, 1, .09], left=.22,
                           right=.90, top=.90, bottom=.035, hspace=.11, wspace=.07)
    diff = high - low
    extent = max(abs(low).max(), abs(high).max())
    labels = (r"Weaker damping" + "\n" + r"$\gamma = 0.375$",
              r"Stronger damping" + "\n" + r"$\gamma = 0.925$",
              "Response\nstrong − weak")
    for row, data in enumerate((low, high, diff)):
        limit = float(extent if row < 2 else abs(diff).max())
        for col, step in enumerate((0, 5, 10, 19)):
            ax = fig.add_subplot(grid[row, col])
            im = ax.imshow(data[step], cmap="RdBu_r", vmin=-limit, vmax=limit,
                           origin="lower", interpolation="nearest", rasterized=True)
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(f"Step {step}", fontsize=10)
            if col == 0:
                ax.text(-.15, .5, labels[row], transform=ax.transAxes,
                        ha="right", va="center", fontsize=9)
        if row > 0:
            cax = fig.add_subplot(grid[:2, 4] if row == 1 else grid[2, 4])
            left, bottom, width, height = cax.get_position().bounds
            cax.set_position((left, bottom + .05*height, width, .90*height))
            fig.colorbar(im, cax=cax, ticks=[-limit, 0, limit], format="%.2f")
            cax.tick_params(labelsize=8, length=2)
    with rc_context({"pdf.fonttype": 42}):
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=.03)


@torch.inference_mode()
def rollout(model, state0, mu):
    """Generate 19 standardized frames using only frame zero and fixed parameters."""
    state = state0
    frames = []
    for _ in range(19):
        thermal.checkpoint()
        state = model.step(state, mu).float()
        frames.append(state)
    return torch.stack(frames, dim=1)


@torch.inference_mode()
def predict(model, states, mu, stats, device, batch_size, bf16=False):
    """Predict a batch of trajectories. Inputs and outputs are in physical units."""
    if model is None:  # Exact persistence, no rounding on a normalization round trip.
        return np.broadcast_to(states[:, :1], states[:, 1:].shape)
    mean, std = (np.asarray(stats[k], np.float32)[:, None, None]
                 for k in ("state_mean", "state_std"))
    mus = ((mu - stats["mu_mean"]) / stats["mu_std"]).astype(np.float32)
    pred = np.empty(states[:, 1:].shape, dtype=np.float32)
    for i in range(0, len(states), batch_size):
        rows = slice(i, i + batch_size)
        initial = torch.from_numpy((states[rows, 0] - mean) / std).to(device)
        cond = torch.from_numpy(mus[rows]).to(device)
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
            sequence = rollout(model, initial, cond)
        pred[rows] = sequence.cpu().numpy() * std + mean
    return pred


def relative_errors(pred, truth):
    """[trajectory, time, channel] errors. Accumulate the spatial norms in FP64."""
    def norm(x):
        return np.linalg.norm(x, axis=(-2, -1))

    target = truth.astype(np.float64, copy=False)
    return norm(pred - target) / np.maximum(norm(target), 1e-8)


def validation_error(model, root, pde, device, batch_size, bf16=False):
    data = load_split(root, pde, "val")
    stats = load_stats(root, pde)
    training = model.training
    model.eval()
    try:
        pred = predict(model, data["states"], data["mu"], stats, device, batch_size, bf16)
        error = float(relative_errors(pred, data["states"][:, 1:]).mean())
        return error if math.isfinite(error) else math.inf
    finally:
        model.train(training)


def derangement(ic_ids, param_ids):
    """Next parameter ID cyclically within each IC. Independent of file order."""
    order = np.empty(len(ic_ids), dtype=int)
    for ic in np.unique(ic_ids):
        rows = np.flatnonzero(ic_ids == ic)
        rows = rows[param_ids[rows].argsort()]
        if len(rows) < 2 or len(np.unique(param_ids[rows])) != len(rows):
            raise ValueError("A derangement needs at least two distinct settings per IC")
        order[rows] = np.roll(rows, -1)
    return order


def response_terms(pred, truth, mu, std, active=(0, 1, 2)):
    """Use the first 2**k rows of bank C, in lexicographic active-axis order."""
    vertices = 2**len(active)
    if not active or len(pred) < vertices:
        raise ValueError("Incomplete response cube")
    scale = np.asarray(std, dtype=np.float64)[:, None, None]
    terms = []
    for axis, j in enumerate(active):
        bit = 1 << (len(active) - 1 - axis)
        low = np.array([i for i in range(vertices) if not i & bit])
        high = low + bit
        delta_mu = mu[high] - mu[low]
        if not ((delta_mu[:, j] > 0).all() and (np.delete(delta_mu, j, axis=1) == 0).all()):
            raise ValueError("Unexpected C-cube pair order")
        target = (truth[high].astype(np.float64) - truth[low]) / scale
        estimate = (pred[high].astype(np.float64) - pred[low]) / scale
        terms.append([np.sum((estimate - target)**2), np.sum(target**2), target.size])
    return np.asarray(terms)


def response_summary(pde, terms, active=(0, 1, 2)):
    result = {}
    for j, (num, den, size) in zip(active, np.sum(terms, axis=0), strict=True):
        name = PARAMS[pde][j]
        rms = math.sqrt(den / size)
        result[name] = {"r": math.sqrt(num / den) if den > 0 else None,
                        "numerator": num, "denominator": den, "pairs": len(terms)*2**(len(active)-1),
                        "signal_rms": rms, "negligible": rms < 1e-8}
    return result


def summarize(errors):
    """Propagate failed trajectories into all affected scores, retaining failure rates."""
    nonfinite = ~np.isfinite(errors).all(axis=(1, 2))
    divergent = (errors > DIVERGENCE).any(axis=(1, 2)) & ~nonfinite
    curve = errors.mean(axis=(0, 2))
    return {
        "mean": errors.mean(), "terminal": curve[-1], "curve": curve.tolist(),
        "steps": {str(i): curve[i-1] for i in STEPS},
        "channel_mean": errors.mean(axis=(0, 1)).tolist(),
        "channel_curve": errors.mean(axis=0).T.tolist(),
        "nonfinite": int(nonfinite.sum()), "divergent": int(divergent.sum()),
        "failure_rate": (divergent | nonfinite).mean(),
        "trajectories": [
            {"mean": e.mean(), "terminal": e[-1].mean(),
             "status": "nonfinite" if nf else "diverged" if dv else "finite"}
            for e, nf, dv in zip(errors, nonfinite, divergent)
        ],
    }


def drift(pde, truth, pred, mu):
    """Mean conservation, dissipation violations and mismatch to true diagnostics."""
    actual = invariants(pde, truth, mu)
    estimated = invariants(pde, np.concatenate((truth[:1], pred)), mu)
    values = {}
    for key, x in estimated.items():
        values[f"{key}_mae"] = np.abs(x[1:] - actual[key][1:]).mean()
        if key == "mean":
            values["max_mean_drift"] = np.abs(x[1:] - x[0]).max()
        else:
            values[f"max_{key}_increase"] = np.maximum(0, np.diff(x)).max()
    return values


def _snapshot(path, truth, pred, title):
    channels = truth.shape[1]
    fig = Figure(figsize=(7, 4.8 * channels), layout="constrained")
    axes = fig.subplots(channels*3, 4)
    fig.suptitle(title, fontsize=12)
    for c in range(channels):
        real, guess = (x[np.asarray(STEPS) - 1, c].astype(float) for x in (truth, pred))
        error = np.abs(guess-real)
        vmax = np.nanmax(np.abs(np.ma.masked_invalid([real, guess])))
        for offset, (name, values) in enumerate(zip(("Truth", "Prediction", "Absolute error"),
                                                     (real, guess, error))):
            row = axes[3*c + offset]
            is_error = offset == 2
            cmap = "magma" if is_error else "RdBu_r"
            limit = np.max(error[np.isfinite(error)], initial=1e-12) if is_error else vmax
            for t, ax, x in zip(STEPS, row, values):
                im = ax.imshow(x, origin="lower", cmap=cmap, vmin=0 if is_error else -limit,
                               vmax=limit, interpolation="nearest")
                if offset == 0:
                    ax.set_title(f"Step {t}", fontsize=10)
                if not np.isfinite(x).all():
                    ax.text(.5, .5, "nonfinite", transform=ax.transAxes, ha="center", color="red")
                ax.set(xticks=[], yticks=[])
            row[0].set_ylabel(name + " (" + "uv"[c] + ")")
            if offset != 0:
                fig.colorbar(im, ax=axes[3*c:3*c+2] if offset == 1 else row, shrink=.85)
    fig.savefig(path, dpi=145)


def _finite(obj):
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_finite(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    return obj


def _evaluate_split(model, root, pde, split, device, batch_size, outdir, bf16):
    data, stats = load_split(root, pde, split), load_stats(root, pde)
    states, mu, ids, params = (data[k] for k in ("states", "mu", "ic_id", "param_id"))
    active = data.get("active", (0, 1, 2))
    shuffled = derangement(ids, params)
    responses, diagnostics, by_ic = [], [], []
    errors = np.empty((len(states), 19, states.shape[2]))
    control = np.empty_like(errors)
    predictions = predict(model, states, mu, stats, device, batch_size, bf16)
    # Evaluation is deterministic and the IC is shared bit-for-bit. A cyclic
    # permutation of mu therefore selects another already computed rollout.
    if not np.array_equal(states[:, 0], states[shuffled, 0]):
        raise ValueError("Cannot permute predictions across different initial states")
    for ic in np.unique(ids):
        thermal.checkpoint()
        rows = np.flatnonzero(ids == ic)
        rows = rows[params[rows].argsort()]
        group = states[rows]
        truth = group[:, 1:]
        pred = predictions[rows]
        errors[rows] = relative_errors(pred, truth)
        other = predictions[shuffled[rows]]
        control[rows] = relative_errors(other, truth)
        record = {"ic_id": int(ic), "mean": errors[rows].mean(),
                  "deranged_mean": control[rows].mean()}
        if split in ("test_param", "test_both"):
            vertices = 2**len(active)
            if not np.array_equal(params[rows[:vertices]], np.arange(vertices)):
                raise ValueError("Incomplete response cube")
            terms = response_terms(pred, truth, mu[rows], stats["state_std"], active)
            responses.append(terms)
            record["response"] = response_summary(pde, [terms], active)
        if split == "test_both" and not by_ic:
            _snapshot(outdir / "fields.png", truth[0], pred[0],
                      f"{pde}   ·   joint holdout   ·   IC {ic}   ·   C0")
        by_ic.append(record)
        diagnostics.extend(drift(pde, x, y, z) for x, y, z in zip(group, pred, mu[rows]))
    result = summarize(errors)
    result.update(by_ic=by_ic, deranged_mean=control.mean(),
                  deranged_failure_rate=summarize(control)["failure_rate"],
                  degradation=control.mean() - result["mean"],
                  invariants={k: np.mean([d[k] for d in diagnostics]) for k in diagnostics[0]})
    for row, ic, param in zip(result["trajectories"], ids, params):
        row.update(ic_id=int(ic), param_id=int(param))
    if responses:
        result["response"] = response_summary(pde, responses, active)
    return _finite(result)


def evaluate(model, root, pde, device, batch_size, outdir, bf16=False):
    """Score each split for one selected checkpoint. None requests persistence."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if model is not None:
        model.eval()
    with np.errstate(invalid="ignore", over="ignore"):
        metrics = {s: _evaluate_split(model, root, pde, s, device, batch_size, outdir, bf16)
                   for s in SPLITS if s != "train"}
    (outdir / "metrics.json").write_text(json.dumps(metrics, allow_nan=False, indent=2),
                                          encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate parameter-blind persistence")
    parser.add_argument("--data", type=Path, default=Path("data/4x/vary3"))
    parser.add_argument("--output", type=Path, default=Path("runs/persistence/vary3"))
    parser.add_argument("--figure", type=Path, default=Path("reports/wave_response.pdf"))
    args = parser.parse_args()
    report = ["# Persistence on the three physical systems", "",
              "Repeat frame zero at all 19 future steps. All scores use physical units. "
              "The mean gives every trajectory, time and channel equal weight.", "",
              "| PDE | Split | Mean | Step 1 | Step 5 | Step 10 | Step 19 | Failures |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for pde in PARAMS:
        folder = args.output / pde
        metrics = evaluate(None, args.data, pde, "cpu", 16, folder)
        (folder / "fingerprint.txt").write_text(fingerprint(args.data, pde), encoding="ascii")
        for split, s in metrics.items():
            report.append(f"| [{pde}]({pde}/metrics.json) | {split} | {s['mean']:.4f} | "
                          + " | ".join(f"{v:.4f}" for v in s["steps"].values())
                          + f" | {s['failure_rate']:.1%} |")
        print(pde, metrics["test_both"]["mean"], flush=True)
    wave = load_split(args.data, "wave", "test_both")
    if wave["active"] == (0, 1, 2):
        wave_figure(wave["states"][0, :, 0], wave["states"][1, :, 0], args.figure)
    report.extend(["", "A failure denotes a nonfinite prediction or a channel error above "
                   f"{DIVERGENCE:g} at any step. Failed trajectories remain in the averages.",
                   "", "Persistence predicts the same trajectory for every parameter vector "
                   "at fixed initial conditions. Every nonzero response therefore has relative "
                   "error 1. Deranging parameters leaves the rollout errors unchanged.", "",
                   "## Representative forecasts", ""])
    report.extend(f"![{pde} persistence]({pde}/fields.png)" for pde in PARAMS)
    (args.output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
