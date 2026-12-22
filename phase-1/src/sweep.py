"""Run Phase I or a subset, one isolated model at a time. Run from phase-1/."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import product
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import traceback

import torch

from audit import audit
from data import PDES
from model import METHODS
import thermal
from training import RECIPE, ROOT, code_digest, dump, resolved, run_one
from variation import LEVELS, ROOT as DATA, generate
from weights import resolve

ARMS = ("scratch", "pretrained")
OUTPUT = Path("runs/phase1")


def expand(level=None, pde=None, method=None, init=None, frozen=False):
    jobs = []
    for k, eq, scheme, arm in product(LEVELS, PDES, METHODS, ARMS):
        if ((level and k != level) or (pde and eq != pde)
                or (method and scheme != method) or (init and arm != init)):
            continue
        rid = f"{eq}-k{k}-{scheme}-{arm}-s0" + ("-frozen" if frozen else "")
        jobs.append(dict(run_id=rid, level=k, pde=eq, method=scheme, init=arm,
                         seed=0, frozen=frozen))
    return jobs


@contextmanager
def exclusive(directory):
    """The OS releases the advisory lock even if the queue is interrupted."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "queue.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Cannot lock {directory}. Check for an active queue.") from exc
        yield


def worker(job, cfg, args, checkpoint):
    torch.set_num_threads(cfg["threads"])
    if cfg["device"] == "mps":
        thermal.enable(args.output)
    if cfg["code"] != code_digest():
        raise RuntimeError("Training source changed during the sweep")
    data_root = args.data / f"vary{job['level']}"
    run_one(job, cfg, data_root, args.output, checkpoint, args.resume)


def refresh(args):
    command = [sys.executable, str(ROOT / "report.py"), "--runs", str(args.output),
               "--data", str(args.data), "--paper"]
    try:
        subprocess.run(command, check=True, timeout=600)
    except (OSError, subprocess.SubprocessError):
        traceback.print_exc()
        return False
    return True


def run(args, jobs):
    done, errors, configs = [], {}, {}
    def status(state, current=None, published=None):
        dump(args.output / "status.json", dict(
            state=state, current=current, finished=done, failed=errors, total=len(jobs),
            pid=os.getpid(), updated=datetime.now(timezone.utc).isoformat(),
            published=published))

    status("verifying")
    device = args.device
    if device == "auto":
        device = ("cuda" if torch.cuda.is_available() else
                  "mps" if torch.backends.mps.is_available() else "cpu")
    if device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Apple MPS was requested but is unavailable")
        thermal.enable(args.output)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(4)
    checkpoint = (resolve(args.checkpoint, offline=args.offline)
                  if any(j["init"] == "pretrained" for j in jobs) else None)
    for level, pde in dict.fromkeys((j["level"], j["pde"]) for j in jobs):
        thermal.checkpoint()
        digest = generate(args.data, pde, level, args.workers)
        cfg = resolved(RECIPE, args.data / f"vary{level}", pde, device)
        if cfg["fingerprint"] != digest:
            raise RuntimeError("Manifest changed while resolving training recipe")
        configs[level, pde] = cfg
        print("Verified", level, pde, digest, cfg["hardware"], device, cfg["precision"], flush=True)
    dump(args.output / "manifest.json", dict(jobs=jobs, recipe=RECIPE, code=code_digest(),
                                             device=device, datasets={
        f"{pde}-{k}": c["fingerprint"] for (k,pde), c in configs.items()}))
    ctx = multiprocessing.get_context("spawn")
    pending = jobs
    for attempt in (1, 2):
        retry = []
        for job in pending:
            rid = job["run_id"]
            path = args.output / rid
            cfg = configs[job["level"], job["pde"]]
            status("running", rid)
            print(datetime.now(timezone.utc).isoformat(), rid, "attempt", attempt, flush=True)
            try:
                proc = ctx.Process(target=worker, args=(job, cfg, args, checkpoint))
                proc.start()
                proc.join()
                if proc.exitcode != 0:
                    raise RuntimeError(f"Worker exited with code {proc.exitcode}")
                summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
                if not summary["complete"]:
                    raise ValueError(summary["error"])
                audit(summary, path)
            except Exception as exc:
                errors[rid] = str(exc)
                traceback.print_exc()
                if args.resume and attempt == 1:
                    retry.append(job)
                status("running")
                continue
            errors.pop(rid, None)
            done.append(rid)
            status("running")
            print(f"Audited {len(done)}/{len(jobs)}", rid, flush=True)
            if args.publish and job["init"] == "pretrained" and len(done) != len(jobs):
                refresh(args)
        pending = retry
        if not pending:
            break
    published = refresh(args) if args.publish else None
    state = "incomplete" if errors else ("report_failed" if published is False else "complete")
    status(state, published=published)
    print(state, len(done), "of", len(jobs), flush=True)
    return int(state != "complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, choices=LEVELS)
    parser.add_argument("--pde", choices=PDES)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--init", choices=ARMS)
    parser.add_argument("--freeze-base", action="store_true")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--publish", action="store_true", help="Refresh Phase I report and paper")
    args = parser.parse_args()
    jobs = expand(args.level, args.pde, args.method, args.init, args.freeze_base)
    if args.publish and jobs != expand():
        parser.error("--publish requires the full unfrozen Phase I matrix")
    if args.dry_run:
        print(json.dumps(dict(recipe=RECIPE, total=len(jobs), jobs=jobs), indent=2))
        return 0
    with exclusive(args.output):
        if not args.resume and any((args.output / j["run_id"]).exists() for j in jobs):
            parser.error("Use --resume to continue or choose a new --output")
        try:
            return run(args, jobs)
        except BaseException as exc:
            dump(args.output / "interrupted.json",
                 dict(message=repr(exc), utc=datetime.now(timezone.utc).isoformat()))
            raise


if __name__ == "__main__":
    raise SystemExit(main())
