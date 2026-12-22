"""Reproduce data, numerical checks, model checks and persistence from phase-1/."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch

from training import dump
from variation import LEVELS, ROOT
from weights import resolve
from sweep import expand, RECIPE


def command(*args, **kwargs):
    print("Running", *args, flush=True)
    return subprocess.run([sys.executable, *map(str, args)], check=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", default=8, type=int)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    Path("reports").mkdir(exist_ok=True)
    if args.workers < 1:
        parser.error("--workers must be positive")
    resolve(offline=args.offline)
    check = command("src/weights.py", "--offline", capture_output=True)
    dump("reports/checkpoint.json", json.loads(check.stdout))
    jobs = expand()
    dump("reports/plan.json", dict(recipe=RECIPE, total=len(jobs), jobs=jobs))
    command("src/checks.py")
    command("-m", "pytest", "-q")
    command("src/verify_data.py", "--workers", args.workers)
    command("src/smoke.py", "--offline", "--device", "cpu")
    if torch.backends.mps.is_available():
        command("src/check_metal.py")
        command("src/probe.py", "--device", "mps")
        command("src/probe.py", "--device", "mps", "--check-reload")
    for k in LEVELS:
        command("src/evaluate.py", "--data", ROOT/f"vary{k}",
                "--output", Path("runs/persistence")/f"vary{k}")
    command("src/report.py")


if __name__ == "__main__":
    main()
