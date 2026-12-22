"""Read live Phase II status. No torch imports or GPU access."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]/"runs"
if not (root/"status.json").exists():
    raise SystemExit("No queue status yet")
s=json.loads((root/"status.json").read_text())
print(s["state"], len(s["completed"]), "of",s["total"],"checked",len(s["failed"]),"errors")
print("Epochs saved",sum(len(json.loads(p.read_text())) for p in root.glob("c*/history.json")))
print("Checkpoints evaluated",len(list(root.glob("c*/epoch-*.json"))))
if s["current"]:
    path=root/s["current"]/"history.json"
    print("Active",s["current"],"saved epochs",len(json.loads(path.read_text())) if path.exists() else 0)
if (root/"thermal.json").exists():
    reading=json.loads((root/"thermal.json").read_text())
    age=(datetime.now(timezone.utc)-datetime.fromisoformat(reading["utc"])).total_seconds()
    print("Thermal sample", reading["state"], f"({age:.0f} seconds ago)", "paused", reading["paused"])
    print(Counter(json.loads(x)["state"] for x in (root/"thermal.jsonl").read_text().splitlines()
                  if x.strip().endswith("}")))
for name,exc in s["failed"].items():
    print(name,exc)
