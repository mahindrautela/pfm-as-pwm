"""Deterministic crossed design and physical, memory-mapped trajectories.

Identifiers for parameters are local to a bank. Row order is IC-major, with the
parameter ID varying fastest. A completed dataset is never overwritten.
"""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy

import solver

PDES = tuple(solver.BOUNDS)
SPLITS = ("train", "val", "test_ic", "test_param", "test_both")


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def design(pde, *, points, splits_plan):
    """Resolve and check the complete split plan before running the solver."""
    physical = {name: solver.parameters(pde, q) for name, q in points.items()}
    seen = set()
    splits = {}
    for name, (ics, bank) in splits_plan.items():
        mus = physical[bank]
        rows = list(product(ics, range(len(mus))))
        for ic, j in rows:
            key = (ic, *mus[j])
            if key in seen:
                raise ValueError(f"Repeated trajectory in {name}: {key}")
            seen.add(key)
        splits[name] = {
            "bank": bank, "ic_id": [i for i, _ in rows],
            "param_id": [j for _, j in rows], "mu": [mus[j].tolist() for _, j in rows],
        }
    return {
        "pde": pde,
        "grid": {"n": solver.N, "domain": "[0,2pi)^2", "axes": ["y", "x"]},
        "axes": ["trajectory", "time", "channel", "y", "x"],
        "channels": ["u", "v"] if pde == "wave" else ["u"],
        "parameter_names": {"wave": ["cx", "cy", "gamma"], "ch": ["a", "b", "kappa"],
                            "advdiff": ["vx", "vy", "D"]}[pde],
        "solver": {
            "source_sha256": _digest(Path(solver.__file__)),
            "scheme": "ETDRK4" if pde == "ch" else "exact Fourier",
            "substeps": 8 if pde == "ch" else 1,
            "cutoff": "abs(kx), abs(ky) < N/4" if pde == "ch" else None,
            "compute": "float64", "storage": "float32",
            "numpy": np.__version__, "scipy": scipy.__version__,
        },
        "times": (np.arange(20) * solver.DT[pde]).tolist(),
        "banks": {b: {"q": q.tolist(), "mu": physical[b].tolist()} for b, q in points.items()},
        "splits": splits,
    }


def _stats(states, mu):
    """Reduce one physical trajectory at a time in float64, training rows only."""
    mu = np.asarray(mu, dtype=np.float64)
    mean = np.zeros(states.shape[2])
    second = np.zeros_like(mean)
    for trajectory in states:
        x = np.asarray(trajectory, dtype=np.float64)
        mean += x.mean(axis=(0, 2, 3))
        second += (x*x).mean(axis=(0, 2, 3))
    mean /= len(states)
    std = np.sqrt(second / len(states) - mean**2)
    mu_mean, mu_std = mu.mean(axis=0), mu.std(axis=0)
    fixed = np.ptp(mu, axis=0) == 0
    # Repeated floating-point values can yield a tiny spurious standard
    # deviation. A fixed physical coordinate must encode as exactly zero.
    mu_mean[fixed] = mu[0, fixed]
    mu_std[fixed] = 1.0
    if not np.all(np.isfinite(np.r_[std, mu_std]) & (np.r_[std, mu_std] > 0)):
        raise ValueError("Nonfinite or constant dynamic channel or invalid parameter scale")
    return {"state_mean": mean.tolist(), "state_std": std.tolist(),
            "mu_mean": mu_mean.tolist(), "mu_std": mu_std.tolist()}


def _shape(manifest, split):
    return (len(manifest["splits"][split]["ic_id"]), 20,
            len(manifest["channels"]), solver.N, solver.N)


def _simulate_rows(path, pde, batch):
    """Each worker owns disjoint rows in the uncommitted memmap."""
    states = np.load(path, mmap_mode="r+", allow_pickle=False)
    for row, ic, mu in batch:
        x = solver.solve(pde, ic, mu)
        if x.shape != states.shape[1:] or not np.array_equal(x[0], solver.initial_state(pde, ic)):
            raise ValueError(f"Inconsistent trajectory for {pde} row {row}")
        states[row] = x
        if not np.isfinite(states[row]).all():
            raise ArithmeticError((pde, row))


def _write_split(path, manifest, split, pool):
    pde = manifest["pde"]
    rows = manifest["splits"][split]
    states = np.lib.format.open_memmap(path, "w+", dtype=np.float32, shape=_shape(manifest, split))
    states.flush()
    # Consecutive jobs with the same mu reuse cached ETDRK4 coefficients.
    jobs = [(i, rows["ic_id"][i], rows["mu"][i])
            for i in sorted(range(len(states)), key=rows["param_id"].__getitem__)]
    pending = [pool.submit(_simulate_rows, path, pde, jobs[i:i+8])
               for i in range(0, len(jobs), 8)]
    for future in pending:
        future.result()
    states.flush()
    if split == "train":
        manifest["stats"] = _stats(states, rows["mu"])
    del states
    rows["sha256"] = _digest(path)


def _metadata(root, pde):
    folder = Path(root) / pde
    raw = (folder / "manifest.json").read_bytes()
    expected = (folder / "manifest.sha256").read_text(encoding="ascii").strip()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Manifest checksum mismatch in {folder}")
    manifest = json.loads(raw)
    if manifest["pde"] != pde:
        raise ValueError(f"Unexpected PDE in {folder}")
    return manifest, expected


def fingerprint(root, pde):
    """Digest of the manifest including split checksums and training statistics."""
    return _metadata(root, pde)[1]


def load_stats(root, pde):
    return _metadata(root, pde)[0]["stats"]


def layout(root, pde):
    manifest, _ = _metadata(root, pde)
    return dict(active=manifest.get("active", [0, 1, 2]),
                split_sizes={k: len(r["ic_id"]) for k, r in manifest["splits"].items()})


def load_split(root, pde, split):
    manifest, _ = _metadata(root, pde)
    rows = manifest["splits"][split]
    # Copy-on-write mappings allow zero-copy torch views without mutating files.
    states = np.load(Path(root) / pde / f"{split}.npy", mmap_mode="c", allow_pickle=False)
    if states.shape != _shape(manifest, split) or states.dtype != np.float32:
        raise ValueError(f"Invalid {pde} {split} states")
    return {"states": states, "times": np.array(manifest["times"]),
            "active": tuple(manifest.get("active", (0, 1, 2))),
            **{k: np.array(rows[k]) for k in ("mu", "ic_id", "param_id")}}


def generate(root, pde, workers=1, *, plan):
    """Publish a complete PDE atomically. Repeated calls verify its checksums."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    dest = root / pde
    if dest.exists():
        manifest, digest = _metadata(root, pde)
        # Compare the entire requested design except values produced on disk.
        existing = {key: value for key, value in manifest.items() if key != "stats"}
        existing["splits"] = {k: {a: v for a, v in r.items() if a != "sha256"}
                              for k, r in manifest["splits"].items()}
        if existing != plan:
            raise ValueError(f"Existing dataset differs from requested design at {dest}")
        for split, rows in manifest["splits"].items():
            if rows["sha256"] != _digest(dest / f"{split}.npy"):
                raise ValueError(f"Corrupt split: {pde} {split}")
        return digest

    manifest = json.loads(json.dumps(plan, allow_nan=False))
    if manifest["pde"] != pde:
        raise ValueError("Dataset plan has the wrong PDE")
    with TemporaryDirectory(dir=root, prefix=f".{pde}-") as staging:
        folder = Path(staging) / pde
        folder.mkdir()
        executor = ProcessPoolExecutor if pde == "ch" and workers > 1 else ThreadPoolExecutor
        with executor(max_workers=workers) as pool:
            for split in SPLITS:
                print(f"Solving {pde} {split}", flush=True)
                _write_split(folder / f"{split}.npy", manifest, split, pool)
        raw = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
        (folder / "manifest.json").write_bytes(raw)
        (folder / "manifest.sha256").write_text(hashlib.sha256(raw).hexdigest(), encoding="ascii")
        folder.rename(dest)
    return fingerprint(root, pde)
