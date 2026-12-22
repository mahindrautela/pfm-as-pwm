"""Audit checkpoint provenance and independently reconstruct paired test RMSEs."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import math
from pathlib import Path

import numpy as np
import torch

from plan import (RUNS, REPORTS, TRAIN, PROTOCOL, TEST, digest, source_digest,
                  load, dump, jobs, data, test_root, order, train_root)
from run import validate
from worker import recipe
import weights


def require(condition, label):
    if not condition:
        raise ValueError(label)


def verify_run(job, manifest, design, peek, full):
    rid=job["id"]
    folder=RUNS/rid
    validate(job,manifest["code"],manifest["design"],manifest["device"])
    summary=load(folder/"summary.json")
    spec=load(folder/"config.json")
    require(all(summary[k]==val for k,val in spec.items()),f"{rid} spec")
    expected=recipe(job)
    require(all(spec["config"][k]==val for k,val in expected.items()),f"{rid} config")
    require(spec["stats"]==design["tasks"][job["task"]]["stats"][str(job["percent"])],
            f"{rid} normalization")
    w=spec["weights"]
    require(w["init"]==job["init"] and w["morph_commit"]==weights.COMMIT and
            not w["active_adapters"] and spec["counts"]["total"]==spec["counts"]["trainable"],rid)
    if job["init"]=="pretrained":
        require(w["sha256"]==weights.SHA256 and not w["missing"] and not w["unexpected"],rid)
    else:
        require("sha256" not in w,rid)
    if full:
        latest=torch.load(folder/"last.pt",map_location="cpu",weights_only=True)
        require(latest["spec"]==spec and latest["history"]==summary["history"] and
                latest["scheduler"]["last_epoch"]==job["updates_per_epoch"]*TRAIN["epochs"] and
                latest["optimizer"]["state"] and latest["rng"],f"{rid} resume state")
        require(all(math.isclose(g["lr"],5e-6) and g["initial_lr"]==5e-5
                    for g in latest["optimizer"]["param_groups"]),f"{rid} final LR")
        del latest
    results={}
    for result in summary["results"]:
        ep=result["epoch"]
        path=folder/f"epoch-{ep:02}.npz"
        if full:
            state=torch.load(path.with_suffix(".pt"),map_location="cpu",weights_only=True)
            require(state["spec"]==spec and state["epoch"]==ep and state["model"],f"{rid} epoch {ep}")
            del state
        with np.load(path,allow_pickle=False) as f:
            sums,example,truth=f["squared_errors"],f["rollout"],f["ground_truth"]
        c=truth.shape[1]
        require(np.array_equal(truth,peek) and np.array_equal(truth[0],example[0]),rid)
        require(np.isfinite(example).all() and sums.shape==(2,512,c) and
                np.isfinite(sums).all() and np.all(sums>=0),rid)
        actual=np.square(example[1:].astype("f8")-truth[1:]).sum(axis=(0,2,3))
        np.testing.assert_allclose(actual,sums[1,0],rtol=1e-11,atol=1e-10)
        np.testing.assert_allclose(sums.sum(1),result["sum_squared_errors"],rtol=1e-11)
        for i,key in enumerate(TEST["metrics"]):
            recomputed=[math.sqrt(math.fsum(v)/(512*19*128**2)) for v in sums[i].T]
            np.testing.assert_allclose(result[key],recomputed,rtol=1e-11)
        results[ep]=(result,sums)
    return spec,results


def collect(full=True):
    design=load(REPORTS/"design.json")
    manifest=load(RUNS/"manifest.json")
    require(manifest["code"]==source_digest() and manifest["design"]==digest(REPORTS/"design.json")
            and design["order"]==order(),"Source or design changed")
    matrix=list(jobs())
    require(matrix==load(REPORTS/"jobs.json"),"Incorrect run matrix")
    examples={}
    for key,task in design["tasks"].items():
        eq,k=key.split("-")
        examples[key]=data.load_split(test_root(k),eq,"test")["states"][0].copy()
        if full:
            for root,split,fp in [(train_root(k),"train",task["training"]),(test_root(k),"test",task["test"])]:
                meta,recorded=data._metadata(root,eq)
                require(recorded==fp and digest(root/eq/f"{split}.npy")==meta["splits"][split]["sha256"],key)
    rows,records,sse=[],{},{}
    for a,b in zip(matrix[::2],matrix[1::2],strict=True):
        if not full and not all((RUNS[j["id"]]/"summary.json").is_file() for j in [a,b]):
            continue
        specs,arms=[],[]
        for j in [a,b]:
            spec,results=verify_run(j,manifest,design,examples[j["task"]],full)
            specs.append(spec)
            arms.append(results)
            records[j["id"]]=[dict(epoch=e,sha256=r["checkpoint_sha256"]) for e,(r,_) in results.items()]
            for ep,(_,sums) in results.items():
                sse[f"{j['id']}-e{ep:02}"]=sums
        require(all(specs[0][key]==specs[1][key] for key in ("stats","config","counts","code","design")),
                f"Unmatched pair {a['id']}")
        for ep in a["score_epochs"]:
            for c,name in enumerate(design["tasks"][a["task"]]["channels"]):
                row={key:a[key] for key in ("case","pde","level","method","percent","trajectories")}
                row.update(epoch=ep,channel=name,updates=ep*a["updates_per_epoch"])
                for j,arm in zip((a,b),arms):
                    for metric in TEST["metrics"]:
                        row[j["init"]+"_"+metric]=arm[ep][0][metric][c]
                rows.append(row)
        if len(records)%24==0:
            print("Verified",len(records),"runs",flush=True)
    return rows,records,sse


def export():
    rows,records,sse=collect()
    totals=PROTOCOL["totals"]
    require(len(records)==totals["unique_runs"] and len(sse)==2*totals["paired_evaluations"] and
            len(rows)==totals["appendix_panels"],"Incomplete matrix")
    require(len({(r["case"],r["percent"],r["epoch"],r["channel"]) for r in rows})==len(rows),"Duplicate")
    queue=load(RUNS/"status.json")
    require(queue["state"]=="complete" and not queue["failed"] and set(queue["completed"])==set(records),
            "Queue status disagrees with records")
    with (REPORTS/"paired.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(REPORTS/"squared_errors.npz",**sse)
    dump(REPORTS/"checkpoint_hashes.json",records)
    history=[h for rid in records for h in load(RUNS/rid/"history.json")]
    summary=dict(runs=len(records),epochs=len(history),updates=sum(h["updates"] for h in history),
                 examples=sum(h["examples"] for h in history),scores=len(sse),
                 paired_channel_rows=len(rows),paired_evaluations=len(sse)//2,
                 test_trajectories=len(sse)*512,source=source_digest(),design=digest(REPORTS/"design.json"),
                 foundation_sha256=weights.SHA256,paired_sha256=digest(REPORTS/"paired.csv"),
                 sums_sha256=digest(REPORTS/"squared_errors.npz"))
    if (RUNS/"thermal.jsonl").exists():
        readings=[__import__("json").loads(line) for line in (RUNS/"thermal.jsonl").read_text().splitlines()]
        elapsed=datetime.fromisoformat(queue["updated"])-datetime.fromisoformat(readings[0]["utc"])
        summary.update(thermal_samples=dict(Counter(r["state"] for r in readings)),
                       paused_observations=sum(r["paused"] for r in readings),
                       last_sample=readings[-1]["state"],elapsed_hours=elapsed.total_seconds()/3600)
    require(summary["updates"]==totals["optimizer_updates"] and len(history)==totals["epochs"],"Budget")
    dump(REPORTS/"verification.json",summary)
    print(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--progress",action="store_true")
    if parser.parse_args().progress:
        rows,records,_=collect(False)
        print("Checked",len(records),"paired arms and",len(rows),"channel comparisons")
    else:
        export()
