"""Resolve the crossed Phase II cases and the immutable sampling plan."""
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import qmc

HOME = Path(__file__).resolve().parents[1]
SHARED = HOME.parent/"phase-1"
sys.path.insert(0, str(SHARED/"src"))
import data
import variation

PROTOCOL = json.loads((HOME/"protocol.json").read_text())
MATRIX = PROTOCOL["matrix"]
TRAIN = PROTOCOL["training"]
TEST = PROTOCOL["test"]
BUDGETS = dict(zip(PROTOCOL["data_study"]["nominal_percent"],
                   PROTOCOL["data_study"]["trajectories"], strict=True))
RUNS = HOME/"runs"
REPORTS = HOME/"reports"
DATA = HOME/"data"
PDE = {"advdiff": "AD", "wave": "WAV", "ch": "CH"}
METHOD = {"fields": "Fields", "controlnet": "Control copy", "adaln": "AdaLN", "additive": "Additive"}


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_digest():
    h = hashlib.sha256()
    for folder, files in ((HOME, ["protocol.json","src/plan.py","src/prepare.py",
                                 "src/score.py","src/worker.py","src/run.py"]),
                          (SHARED/"src", ["data.py","variation.py","solver.py","model.py",
                                          "weights.py","training.py","thermal.py"])):
        for name in files:
            h.update((folder/name).read_bytes())
    return h.hexdigest()


def cases():
    return dict(enumerate(product(MATRIX["levels"], MATRIX["pdes"], MATRIX["methods"]),
                          MATRIX["first_case_id"]))


def jobs():
    # Both arms are consecutive. Score the full-data reference once for both studies.
    for pct in (100, 5, 10, 25, 50):
        n = BUDGETS[pct]
        updates = math.ceil(n * 19 / TRAIN["batch_size"])
        warm = round(updates * TRAIN["epochs"] * TRAIN["warmup_fraction"])
        epochs = PROTOCOL["reference" if pct == 100 else "data_study"]["score_after_epochs"]
        for case, (k, eq, method) in cases().items():
            for arm in MATRIX["initializations"]:
                yield dict(id=f"c{case:02d}-d{pct:03d}-{arm}", case=case, task=f"{eq}-{k}",
                           pde=eq, level=k, method=method, init=arm, seed=MATRIX["seeds"][0],
                           percent=pct, trajectories=n, score_epochs=epochs,
                           updates_per_epoch=updates, warmup=warm)


def order():
    rng = np.random.default_rng(PROTOCOL["data_study"]["subset_order_seed"])
    ic, param, offsets = [rng.permutation(32) for _ in range(3)]
    ids = [int(32*i+param[(pos+d)%32]) for d in offsets for pos,i in enumerate(ic)]
    if sorted(ids) != list(range(1024)):
        raise ValueError("Crossing is incomplete")
    for n in BUDGETS.values():
        for indices in (np.array(ids[:n])//32, np.array(ids[:n])%32):
            if len(set(indices)) != 32 or np.ptp(np.bincount(indices)) > 1:
                raise ValueError("Unbalanced prefix")
    return ids


def test_plan(eq, k):
    base = variation.expanded_plan(eq, k)
    active = sorted(MATRIX["active_slot_order_zero_based"][eq][:k])
    assert active == base["active"]
    q = np.full((TEST["parameter_count"],3), .5)
    seed = TEST["seed_by_level"][str(k)]
    q[:,active] = qmc.LatinHypercube(d=k, seed=seed).random(len(q))
    ic = TEST["ic_ids"]
    design = data.design(eq, points={"T":q}, splits_plan={"test":(ic,"T")})
    old = {tuple(row) for b in base["banks"].values() for row in b["mu"]}
    new = set(map(tuple, design["banks"]["T"]["mu"]))
    used = {i for s in base["splits"].values() for i in s["ic_id"]}
    if old & new or len(new) != 32 or set(ic) & used or len(set(ic)) != 16:
        raise ValueError("Test holdout overlap")
    return dict(design, level=k, active=active, seed=seed)


def train_root(k):
    return SHARED/"data"/"4x"/f"vary{k}"


def test_root(k):
    return DATA/f"vary{k}"


if __name__ == "__main__":
    print(json.dumps(list(jobs()), indent=2))
