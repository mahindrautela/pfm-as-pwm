"""Independently reduce saved trajectory errors and response sums after Phase I."""
import argparse
from collections import Counter
from datetime import datetime
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean

from sweep import expand, OUTPUT
from training import dump
from variation import expanded_plan, LEVELS
from data import PDES


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(actual, expected, context):
    if actual is None or not isclose(actual, expected, abs_tol=1e-12, rel_tol=1e-10):
        raise ValueError(f"Inconsistent {context}: {actual} vs {expected}")


def verify(folder, portable):
    evidence = read(portable/"results.json")
    if not evidence["complete"] or len(evidence["pairs"]) != 36:
        raise ValueError("A complete Phase I report is required")
    plans = {(pde,k):expanded_plan(pde,k) for pde in PDES for k in LEVELS}
    n_epochs = updates = examples = trajectories = axes = 0
    failures = {"nonfinite": 0, "divergent": 0}
    for job in expand():
        rid = job["run_id"]
        record = read(folder/rid/"summary.json")
        compact = evidence["runs"][rid]
        if any(record[key] != compact[key] for key in record if key != "metrics"):
            raise ValueError(f"Portable result mismatch for {rid}")
        history = record["history"]
        n_epochs += len(history)
        updates += history[-1]["updates"]
        examples += history[-1]["examples"]
        plan = plans[job["pde"],job["level"]]
        for split, metrics in record["metrics"].items():
            context = f"{rid}/{split}"
            rows = metrics["trajectories"]
            paired = compact["metrics"][split]
            if {k:v for k,v in metrics.items() if k != "trajectories"} != paired:
                raise ValueError(f"Metrics differ for {context}")
            expected = plan["splits"][split]
            for name in ("ic_id","param_id"):
                if [x[name] for x in rows] != expected[name]:
                    raise ValueError(f"Design mismatch in {context}")
            trajectories += len(rows)
            for key in failures:
                failures[key] += metrics[key]
            if any(x["status"] != "finite" for x in rows):
                raise ValueError(f"Review trajectory failures in {context}")
            for stat in ("mean", "terminal"):
                check(paired[stat], mean(x[stat] for x in rows), context)
            check(paired["mean"], mean(paired["curve"]), context)
            check(paired["mean"], mean(paired["channel_mean"]), context)
            check(paired["mean"], mean(x["mean"] for x in paired["by_ic"]), context)
            check(paired["deranged_mean"], mean(x["deranged_mean"] for x in paired["by_ic"]), context)
            for key, result in paired.get("response", {}).items():
                terms = [x["response"][key] for x in paired["by_ic"]]
                check(result["r"],sqrt(sum(x["numerator"] for x in terms) /
                                       sum(x["denominator"] for x in terms)), context)
                axes += 1
    for pair in evidence["pairs"]:
        a,b = (evidence["runs"][rid] for rid in pair["ids"])
        for split in ("val", "test_ic", "test_param", "test_both"):
            for metric, scores in pair[split].items():
                for arm, run in (("scratch",a),("pretrained",b)):
                    m = run["metrics"][split]
                    if metric == "mean":
                        check(scores[arm],m["mean"],metric)
                    elif metric.startswith("response."):
                        check(scores[arm],m["response"][metric.split(".")[1]]["r"],metric)
                s,p = scores["scratch"],scores["pretrained"]
                check(scores["difference"],s-p,metric)
                if s:
                    check(scores["gain"],100*(1-p/s),metric)
                elif scores["gain"] is not None:
                    raise ValueError("Unexpected gain for zero denominator")
    summary = dict(runs=len(evidence["runs"]), matched_pairs=len(evidence["pairs"]),
                   epochs=n_epochs, updates=updates, transition_presentations=examples,
                   evaluated_trajectories_including_validation=trajectories,
                   response_scores_both_splits=axes, failures=failures,
                   cumulative_gpu_event_hours=sum(r["history"][-1]["gpu_seconds"] or 0
                                                   for r in evidence["runs"].values())/3600)
    if (folder/"thermal.jsonl").is_file():
        records = [json.loads(line) for line in (folder/"thermal.jsonl").read_text().splitlines()]
        summary["thermal"] = dict(samples=dict(Counter(x["state"] for x in records)),
                                  paused_samples=sum(x["paused"] for x in records),
                                  final=records[-1]["state"])
        status = read(folder/"status.json")
        if status["state"] == "complete" and status["total"] == 72:
            first = datetime.fromisoformat(records[0]["utc"])
            last = datetime.fromisoformat(status["updated"])
            summary["queue_elapsed_hours"] = (last-first).total_seconds()/3600
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=OUTPUT)
    parser.add_argument("--report", type=Path, default=Path("reports/phase1"))
    args = parser.parse_args()
    result = verify(args.runs, args.report)
    dump(args.report/"verification.json",result)
    print(json.dumps(result, indent=2))
