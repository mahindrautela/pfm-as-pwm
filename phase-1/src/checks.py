"""Independent float64 acceptance checks. No GPU, PyTorch or dataset required."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.linalg import expm

from data import PDES
from variation import banks, expanded_plan
import solver


def check_modes():
    """Use a translated plane wave and a matrix exponential, including k=0."""
    x, y = np.meshgrid(*[2 * np.pi * np.arange(solver.N) / solver.N] * 2)
    kx, ky = 2, -3
    phase = kx * x + ky * y
    mode = np.cos(phase)
    vx, vy, diff = 0.4, -0.7, 0.02
    t = (np.arange(20) * solver.DT["advdiff"])[:, None, None]
    expected = 0.3 + np.cos(phase - (kx * vx + ky * vy) * t) * np.exp(
        -diff * (kx**2 + ky**2) * t
    )
    with patch.object(solver, "initial_state", return_value=(0.3 + mode)[None]):
        adv = solver.solve("advdiff", 0, (vx, vy, diff))[:, 0]
    np.testing.assert_allclose(adv, expected, rtol=0, atol=1e-12)

    cx, cy, gamma = 1.3, 0.7, 0.9
    omega2 = (kx * cx)**2 + (ky * cy)**2
    # Give both the constant and oscillatory parts a nonzero velocity.
    oscillatory = np.array([0.65, -1.1])
    constant = np.array([0.27, 0.31])

    def exact(time):
        def evolve(w2, values):
            matrix = np.array([[0., 1.], [-w2, -gamma]])
            return (expm(matrix * time) @ values)[:, None, None]
        return evolve(omega2, oscillatory) * mode + evolve(0, constant)

    target = np.stack([exact(i * solver.DT["wave"]) for i in range(20)])
    with patch.object(solver, "initial_state", return_value=target[0]):
        wave = solver.solve("wave", 0, (cx, cy, gamma))
    np.testing.assert_allclose(wave, target, rtol=0, atol=1e-12)
    return {"advdiff": float(np.abs(adv - expected).max()),
            "wave": float(np.abs(wave - target).max())}


def check_corners(pde):
    """Validate initial states, invariants and convergence at all extreme settings."""
    channels = 2 if pde == "wave" else 1
    initial = solver.initial_state(pde, 0)
    plan = expanded_plan(pde, 3)
    times = np.array(plan["times"])
    np.testing.assert_allclose(np.diff(times), solver.DT[pde], rtol=0, atol=1e-15)
    if times[0] != 0 or len(times) != 20 or not np.all(np.diff(times) > 0):
        raise AssertionError(f"Invalid times for {pde}")
    corners = []
    for j, mu in enumerate(plan["banks"]["A"]["mu"][:8]):
        x = solver.solve(pde, 0, mu)
        if (x.shape != (20, channels, solver.N, solver.N)
                or x.dtype != np.float64 or not np.isfinite(x).all()):
            raise AssertionError(f"Invalid trajectory for {pde} corner {j}")
        np.testing.assert_array_equal(x[0], initial)
        if j == 0:
            np.testing.assert_array_equal(x, solver.solve(pde, 0, mu))

        values = solver.invariants(pde, x, mu)
        row = {}
        if "mean" in values:
            drift = float(np.abs(values["mean"] - values["mean"][0]).max())
            if not drift < 1e-10:
                raise AssertionError(f"{pde} mean drift {drift} at {mu}")
            row["abs_mean_drift"] = drift
        key = "l2" if pde == "advdiff" else "energy"
        increase = float(np.diff(values[key]).max(initial=0.0))
        if not increase <= 1e-9:
            raise AssertionError(f"{pde} {key} increased by {increase} at {mu}")
        row[f"{key}_increase"] = increase
        if pde == "ch":
            fine = solver.solve(pde, 0, mu, nsub=16)
            error = float(np.linalg.norm(x[-1] - fine[-1]) / np.linalg.norm(fine[-1]))
            if not error < 1e-4:
                raise AssertionError(f"CH relative L2 error {error} at {mu}")
            row["relative_l2_8_vs_16"] = error
        corners.append(row)

    summary = {"max_" + k: max(r[k] for r in corners) for k in corners[0]}
    summary["corners"] = corners
    return summary


def check_response(pde):
    """Unscaled pooled signal norms, IC 0, frames 1–19, four edges per axis."""
    cube = banks((0, 1, 2))["C"][:8]
    states = np.stack([solver.solve(pde, 0, solver.parameters(pde, q)) for q in cube])
    np.testing.assert_array_equal(states[:, 0], np.broadcast_to(states[0, 0], states[:, 0].shape))
    signal = []
    for j in range(3):
        # Lexicographic vertices put low and high endpoints in corresponding order.
        hi = states[cube[:, j] == 0.75, 1:]
        lo = states[cube[:, j] == 0.25, 1:]
        signal.append(float(np.sqrt(np.sum((hi - lo)**2))))
    threshold = 1e-8 * np.sqrt(np.sum(states[:, 1:]**2))
    return {"response": signal, "near_zero_indices": [i for i, v in enumerate(signal) if v <= threshold],
            "near_zero_threshold": float(threshold)}, states[0]


def save_snapshots(path, examples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 4, figsize=(8.3, 7.8), layout="constrained")
    fields = [
        ("Advection–diffusion", examples["advdiff"][:, 0]),
        ("Displacement", examples["wave"][:, 0]),
        ("Velocity", examples["wave"][:, 1]),
        ("Cahn–Hilliard", examples["ch"][:, 0]),
    ]
    for row, (name, frames) in enumerate(fields):
        limit = np.max(np.abs(frames))
        for col, step in enumerate([0, 5, 10, 19]):
            ax = axes[row, col]
            img = ax.imshow(frames[step], vmin=-limit, vmax=limit, cmap="RdBu_r", origin="lower")
            ax.set(xticks=[], yticks=[])
            if col == 0:
                ax.set_ylabel(name)
            if row == 0:
                ax.set_title(f"Frame {step}")
        fig.colorbar(img, ax=axes[row, :], shrink=0.8)
    fig.suptitle("Reference trajectories for IC 0 at q = (0.25, 0.25, 0.25)")
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = {"mode_max_abs_error": check_modes()}
    examples = {}
    for pde in PDES:
        summary = check_corners(pde)
        response, examples[pde] = check_response(pde)
        summary.update(response)
        report[pde] = summary
        print(pde, {k: v for k, v in summary.items() if k != "corners"}, flush=True)
    save_snapshots(output / "snapshots.png", examples)
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/checks"))
    run(parser.parse_args().output)
