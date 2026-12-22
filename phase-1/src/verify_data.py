"""Verify design, bytes, frame zero, train-only normalization and response edges."""
import argparse
from pathlib import Path
import numpy as np

import data
import solver
import thermal
import variation
from evaluate import response_terms, response_summary
from training import dump


def verify(root, pde, level, workers):
    digest = variation.generate(root, pde, level, workers)
    base = root / f"vary{level}"
    stats = data.load_stats(base, pde)
    signals = {}
    for split in data.SPLITS:
        rows = data.load_split(base, pde, split)
        x, mu, active = rows["states"], rows["mu"], rows["active"]
        normalized = (mu - stats["mu_mean"]) / stats["mu_std"]
        if not np.isfinite(normalized).all() or np.any(np.delete(normalized, active, axis=1)):
            raise ValueError(f"Invalid conditioning in {split}")
        if split == "train" and data._stats(x, mu) != stats:
            raise ValueError("Statistics disagree with the training split")
        terms = []
        for ic in np.unique(rows["ic_id"]):
            thermal.checkpoint()
            indices = np.flatnonzero(rows["ic_id"] == ic)
            wanted = solver.initial_state(pde, ic).astype(np.float32)
            if not np.all(x[indices, 0] == wanted):
                raise ValueError(f"Frame zero mismatch for {pde} IC {ic}")
            if not np.isfinite(x[indices]).all():
                raise ValueError(f"Nonfinite states for {pde} IC {ic}")
            if split in ("test_param", "test_both"):
                corners = indices[:2**level]
                y = x[corners, 1:]
                terms.append(response_terms(np.zeros_like(y), y, mu[corners],
                                            stats["state_std"], active))
        if terms:
            signals[split] = response_summary(pde, terms, active)
            for key, entry in signals[split].items():
                if entry["pairs"] != 16*2**(level-1) or entry["r"] != 1 or entry["negligible"]:
                    raise ValueError(f"Check response signal for {pde} {key} {split}")
    return dict(fingerprint=digest, level=level, pde=pde, split_sizes=variation.SIZES,
                shared_frame_zero=True, finite=True, stats=stats, blind_response=signals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=variation.ROOT)
    parser.add_argument("--output", type=Path, default=Path("reports/datasets.json"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    result = {}
    for level in variation.LEVELS:
        for pde in data.PDES:
            row = verify(args.data, pde, level, args.workers)
            result[f"{pde}-{level}"] = row
            print(pde, level, row["fingerprint"], flush=True)
    dump(args.output, result)
