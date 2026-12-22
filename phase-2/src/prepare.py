"""Verify the six training pools, compute prefix statistics and generate new joint holdouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import product
from tempfile import TemporaryDirectory

import numpy as np

from plan import (MATRIX, BUDGETS, REPORTS, test_root, train_root, order, data,
                  test_plan, variation, digest, dump, jobs)
import solver
import thermal


def holdout(eq, k, workers):
    plan = test_plan(eq, k)
    root = test_root(k)
    root.mkdir(exist_ok=True, parents=True)
    dest = root/eq
    if not dest.exists():
        with TemporaryDirectory(dir=root) as tmp:
            path = root/tmp/eq
            path.mkdir()
            executor = ProcessPoolExecutor if eq == "ch" else ThreadPoolExecutor
            with executor(max_workers=workers) as pool:
                data._write_split(path/"test.npy", plan, "test", pool)
            dump(path/"manifest.json", plan)
            (path/"manifest.sha256").write_text(digest(path/"manifest.json"))
            path.rename(dest)
    manifest, fp = data._metadata(root, eq)
    plan["splits"]["test"]["sha256"] = digest(dest/"test.npy")
    if manifest != plan:
        raise ValueError(f"Mismatch in {dest}")
    rows = data.load_split(root, eq, "test")
    for ic in np.unique(rows["ic_id"]):
        thermal.checkpoint()
        group = rows["states"][rows["ic_id"] == ic]
        ref = solver.initial_state(eq, ic).astype("f4")
        if len(group) != 32 or not np.all(group[:,0] == ref) or not np.isfinite(group).all():
            raise ValueError(f"Invalid test row for {eq} {k} {ic}")
    return fp, plan["banks"]["T"], list(map(int, np.unique(rows["ic_id"])))


def prepare(eq, k, workers, indices):
    path = train_root(k)
    fp = variation.generate(path.parent, eq, k, workers)
    train = data.load_split(path, eq, "train")
    subsets = {}
    for pct,n in BUDGETS.items():
        thermal.checkpoint()
        rows = indices[:n]
        stats = data._stats(train["states"][rows], train["mu"][rows])
        if not all(np.all((train["mu"][:,j]-stats["mu_mean"][j])==0)
                   for j in set(range(3))-set(train["active"])):
            raise ValueError("Fixed slot drift")
        if pct == 100:
            for name,val in stats.items():
                np.testing.assert_allclose(val,data.load_stats(path,eq)[name],atol=1e-12)
        subsets[str(pct)] = stats
    test_fp, bank, ids = holdout(eq, k, workers)
    return dict(training=fp, test=test_fp, test_vectors=bank, test_ic=ids, stats=subsets,
                channels=["u","v"] if eq == "wave" else ["u"],
                train_ic=train["ic_id"][::32].tolist(), train_mu=train["mu"][:32].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if __import__("sys").platform == "darwin":
        thermal.enable(REPORTS.parent/"runs"/"preparation")
    indices = order()
    summary = {}
    for k,eq in product(MATRIX["levels"], MATRIX["pdes"]):
        key = f"{eq}-{k}"
        print("Preparing", key, flush=True)
        summary[key] = prepare(eq,k,args.workers,indices)
        print(key,summary[key]["test"],flush=True)
    dump(REPORTS/"design.json",dict(order=indices, tasks=summary))
    dump(REPORTS/"jobs.json",list(jobs()))
