"""Read local queue progress without touching training files or importing torch."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path


def read(path, fallback=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else fallback


def status(folder):
    info = read(folder/"status.json")
    if not info:
        print("No queue status yet in", folder)
        return
    print(f"{info['state']} | {len(info['finished'])}/{info['total']} audited | "
          f"{len(info['failed'])} recorded errors | PID {info['pid']}")
    if info["current"]:
        history = read(folder/info["current"]/"history.json", [])
        print(info["current"], f"| {len(history)}/20 epochs saved")
        if history:
            last = history[-1]
            print("Most recent validation", last["val_error"], "| updates", last["updates"])
    health = read(folder/"thermal.json")
    if health:
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(health["utc"])).total_seconds()
        counts = Counter(json.loads(line)["state"] for line in
                         (folder/"thermal.jsonl").read_text().splitlines() if line.endswith("}"))
        print("Thermal sample", health["state"], f"({age:.0f} seconds ago)",
              "| paused", health["paused"], "| observations", dict(counts))
        if age > 120 and info["state"] == "running":
            print("No recent reading. Check the process and logs before assuming progress.")
    for key, reason in info["failed"].items():
        print(key, reason)
    if (folder/"interrupted.json").exists():
        print("Last recorded interruption", read(folder/"interrupted.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/phase1"))
    status(parser.parse_args().runs)
