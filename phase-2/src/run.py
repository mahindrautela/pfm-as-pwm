"""Serial checkpointed sweep. A failed arm is retried once after the first pass."""
import argparse
from datetime import datetime, timezone
import os
import subprocess
import sys
import traceback

from plan import (RUNS, REPORTS, HOME, SHARED, TRAIN, dump, jobs, load, digest,
                  source_digest, train_root, test_root, data)
from sweep import exclusive
import thermal
import torch
import weights


def now():
    return datetime.now(timezone.utc).isoformat()


def validate(job, code, design, device):
    folder = RUNS/job["id"]
    summary = load(folder/"summary.json")
    if not summary["complete"] or summary["job"]!=job or summary["code"]!=code or summary["design"]!=design:
        raise ValueError("Summary mismatch")
    if summary["config"]["device"]!=device:
        raise ValueError("Hardware mismatch")
    if summary["history"]!=load(folder/"history.json") or len(summary["history"])!=TRAIN["epochs"]:
        raise ValueError("Missing training history")
    for i,h in enumerate(summary["history"],1):
        if (h["epoch"],h["updates"],h["examples"]) != (i,job["updates_per_epoch"],job["trajectories"]*19):
            raise ValueError("Training budget mismatch")
    if [x["epoch"] for x in summary["results"]]!=job["score_epochs"]:
        raise ValueError("Wrong test checkpoints")
    for row in summary["results"]:
        path = folder/f"epoch-{row['epoch']:02}.json"
        if (row!=load(path) or row["samples"]!=512 or
                digest(path.with_suffix(".npz"))!=row["arrays_sha256"] or
                digest(path.with_suffix(".pt"))!=row["checkpoint_sha256"]):
            raise ValueError("Missing or inconsistent test evidence")


def execute(device):
    if device=="mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is not available")
        thermal.enable(RUNS)
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    weights.upstream()
    weights.resolve(directory=SHARED/"deps",offline=True)
    code,design = source_digest(),digest(REPORTS/"design.json")
    matrix = list(jobs())
    if load(REPORTS/"jobs.json")!=matrix:
        raise ValueError("Unexpected job plan")
    meta = dict(device=device,code=code,design=design,torch=str(torch.__version__))
    if (RUNS/"manifest.json").exists() and meta!=load(RUNS/"manifest.json"):
        raise ValueError("Resume requires the original source, hardware and data")
    dump(RUNS/"manifest.json",meta)
    completed,failed = [],{}
    def record(stage,job=None):
        dump(RUNS/"status.json",dict(state=stage,updated=now(),pid=os.getpid(),
                                     current=job,completed=completed,failed=failed,total=len(matrix)))
    record("verifying")
    for key,task in load(REPORTS/"design.json")["tasks"].items():
        eq,k = key.split("-")
        for root,split,fp in [(train_root(k),"train",task["training"]),(test_root(k),"test",task["test"])]:
            thermal.checkpoint()
            manifest,actual = data._metadata(root,eq)
            if actual!=fp or digest(root/eq/f"{split}.npy")!=manifest["splits"][split]["sha256"]:
                raise ValueError(f"Changed data in {key}")
        print(now(), "verified", key, flush=True)
    pending = matrix
    for attempt in (1,2):
        retry = []
        for job in pending:
            rid = job["id"]
            record("running",rid)
            print(now(),rid,"attempt",attempt,flush=True)
            try:
                if not (RUNS/rid/"summary.json").is_file():
                    subprocess.run([sys.executable,"-u",str(HOME/"src/worker.py"),rid,device,
                                    code,design],check=True)
                validate(job,code,design,device)
            except Exception as exc:
                traceback.print_exc()
                failed[rid] = str(exc)
                retry.append(job)
            else:
                completed.append(rid)
                failed.pop(rid,None)
                print(now(),"checked",len(completed),"/",len(matrix),rid,flush=True)
            record("running")
        pending = retry
        if not pending:
            break
    record("incomplete" if failed else "complete")
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=["mps","cuda","cpu"],default="mps")
    parser.add_argument("--detach",action="store_true",help="Detached macOS user session")
    args = parser.parse_args()
    RUNS.mkdir(exist_ok=True)
    if args.detach:
        if sys.platform!="darwin" or args.device!="mps":
            parser.error("Detached mode requires macOS and MPS")
        with (RUNS/"stdout.log").open("ab") as out, (RUNS/"stderr.log").open("ab") as err:
            proc = subprocess.Popen(["/usr/bin/caffeinate","-i",sys.executable,"-u",
                                     str(HOME/"src/run.py"),"--device","mps"],
                                    stdout=out,stderr=err,stdin=subprocess.DEVNULL,
                                    start_new_session=True,cwd=HOME)
        print("Started queue process",proc.pid,flush=True)
        return 0
    with exclusive(RUNS):
        return execute(args.device)


if __name__=="__main__":
    raise SystemExit(main())
