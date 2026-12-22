"""Generate 4x training and holdout data for one, two or three varying coefficients."""
import argparse
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.stats import qmc

import data

ROOT = Path("data/4x")
RANK = {"advdiff": (0, 1, 2), "wave": (0, 1, 2), "ch": (0, 2, 1)}
LEVELS = (1, 2, 3)
# The two blocks in each bank give disjoint identifiers except for the
# intentional reuse of training ICs and joint/test-IC shared fields.
TRAIN = [*range(16), *range(28, 44)]
VALID = [*range(16, 20), *range(44, 48)]
NEW = [*range(20, 28), *range(48, 56)]
FAMILIAR = [*range(8), *range(28, 36)]
DESIGN = {"train": (TRAIN, "A"), "val": (VALID, "B"), "test_ic": (NEW, "A"),
          "test_param": (FAMILIAR, "C"), "test_both": (NEW, "C")}
SIZES = dict(train=1024, val=128, test_ic=512, test_param=512, test_both=512)


def banks(active):
    """Cross actual k-dimensional corners and LHS points. Fix all other axes."""
    k = len(active)
    corners = np.array(list(product([0., 1.], repeat=k)))
    result = {}
    for key, size, seed in (("A", 16, 1701), ("B", 8, 1702), ("C", 16, 1703)):
        anchor = {"A": corners, "B": np.empty((0,k)), "C": .25 + .5*corners}[key]
        # Anchor corners precede two independently stratified interior blocks.
        interior = qmc.LatinHypercube(d=k, seed=seed).random(size-len(anchor))
        additional = qmc.LatinHypercube(d=k, seed=seed+100).random(size)
        points = np.full((2*size, 3), 0.5)
        points[:, active] = np.vstack([anchor, interior, additional])
        result[key] = points
    return result


def expanded_plan(pde, level):
    if level not in LEVELS:
        raise ValueError("Expected one, two or three varying coefficients")
    # Axis order in the solver and the network never changes, even for (a, kappa).
    active = tuple(sorted(RANK[pde][:level]))
    plan = data.design(pde, points=banks(active), splits_plan=DESIGN)
    plan.update(active=list(active), design="4x", level=level,
                fixed={key: plan["banks"]["A"]["mu"][0][i]
                       for i,key in enumerate(plan["parameter_names"]) if i not in active})
    all_mu = []
    for name, bank in plan["banks"].items():
        mu = np.array(bank["mu"])
        if tuple(np.flatnonzero(np.ptp(mu, axis=0))) != active:
            raise ValueError(f"Unexpected variations in {name}")
        all_mu.extend(map(tuple, mu))
    if len(set(all_mu)) != len(all_mu):
        raise ValueError("Parameter vectors must be unique across A, B and C")
    if {s:len(rows["ic_id"]) for s,rows in plan["splits"].items()} != SIZES:
        raise ValueError("Incorrect number of trajectories")
    return plan


def generate(root, pde, level, workers):
    folder = Path(root)/f"vary{level}"
    plan = expanded_plan(pde, level)
    return data.generate(folder, pde, workers, plan=plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--level", type=int, choices=LEVELS)
    parser.add_argument("--pde", choices=data.PDES)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    for k in [args.level] if args.level else LEVELS:
        for eq in [args.pde] if args.pde else data.PDES:
            print(eq, k, generate(args.root, eq, k, args.workers), flush=True)
