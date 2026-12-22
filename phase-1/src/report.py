"""Build portable Phase I evidence only from verified, matched runs."""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

from audit import audit
from data import fingerprint
from evaluate import wave_figure
from data import load_split
from sweep import expand, OUTPUT, DATA, RECIPE
from training import code_digest, dump
from variation import LEVELS
from evaluate import PARAMS

REPORT = Path("reports/phase1")
LABEL = {"advdiff": "AD", "wave": "WAV", "ch": "CH"}
SPLITS = ("test_ic", "test_param", "test_both")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(a, b):
    delta = None if a is None or b is None else a-b
    return dict(scratch=a, pretrained=b, difference=delta,
                gain=100*delta/a if delta is not None and a else None)


def scores(m):
    """Flatten summary measures and keep the per-IC evidence separately."""
    for name in ("mean", "terminal", "deranged_mean", "degradation", "failure_rate",
                 "deranged_failure_rate"):
        yield name, m[name]
    for t, value in enumerate(m["curve"], 1):
        yield f"step.{t}", value
    for c, value in enumerate(m["channel_mean"]):
        yield f"channel.{c}", value
    for name, entry in m.get("response", {}).items():
        yield f"response.{name}", entry["r"]
    yield from m["invariants"].items()


def pair(left, right):
    if (left["config"] != right["config"] or left["counts"] != right["counts"] or
            any(left[k] != right[k] for k in ("level", "method", "pde", "seed", "frozen"))
            or [left["init"], right["init"]] != ["scratch", "pretrained"]):
        raise ValueError("The two arms are not matched")
    result = {key: left[key] for key in ("pde", "level", "method", "seed")}
    result["ids"] = [left["run_id"], right["run_id"]]
    for split in left["metrics"]:
        a, b = (dict(scores(x["metrics"][split])) for x in (left, right))
        if set(a) != set(b):
            raise ValueError("Different metrics in a matched pair")
        result[split] = {key: compare(a[key], b[key]) for key in a}
    return result


def shared_cost(runs):
    """Only compare methods once all eight arms for the dataset are available."""
    if len(runs) != 8:
        return []
    cfg = runs[0]["config"]
    if not all(r["config"] == cfg for r in runs):
        raise ValueError("Mixed training settings inside a cost comparison")
    timer = "seconds" if cfg["device"] == "cpu" else "gpu_seconds"
    cap = min(r["history"][-1][timer] for r in runs)
    rows = []
    for run in runs:
        eligible = [h for h in run["history"] if h[timer] <= cap and h["val_error"] is not None]
        best = min(eligible, key=lambda h: h["val_error"], default={})
        rows.append(dict(run_id=run["run_id"], timer=timer, cap=cap, epoch=best.get("epoch"),
                         seconds=best.get(timer), validation=best.get("val_error")))
    return rows


def compact(metrics):
    return {s: {k: v for k, v in row.items() if k != "trajectories"} for s, row in metrics.items()}


def collect(root, data, baseline, output):
    jobs = expand()
    evidence = dict(planned=len(jobs), audited=[], pending={}, pairs=[], runs={}, persistence={},
                    shared_cost=[], source=code_digest())
    fingerprints = {}
    for k in LEVELS:
        for eq in PARAMS:
            key = f"{eq}-{k}"
            fp = fingerprint(data/f"vary{k}", eq)
            fingerprints[key] = fp
            folder = baseline/f"vary{k}"/eq
            if (folder/"fingerprint.txt").read_text().strip() != fp:
                raise ValueError(f"Baseline mismatch at {key}")
            metrics = load(folder/"metrics.json")
            if any(v["r"] != 1 for s in SPLITS[1:] for v in metrics[s]["response"].values()):
                raise ValueError("Persistence must predict zero response")
            evidence["persistence"][key] = compact(metrics)
    evidence["datasets"] = fingerprints
    for i in range(0, len(jobs), 2):
        arms = []
        for job in jobs[i:i+2]:
            rid = job["run_id"]
            path = root / rid
            if not (path/"summary.json").is_file():
                evidence["pending"][rid] = "awaiting final evaluation"
                continue
            r = load(path/"summary.json")
            if not r.get("complete"):
                evidence["pending"][rid] = r.get("error", "incomplete")
                continue
            cfg = r["config"]
            if (any(r[key] != value for key, value in job.items())
                    or cfg["fingerprint"] != fingerprints[f"{r['pde']}-{r['level']}"]
                    or cfg["code"] != evidence["source"]
                    or any(cfg[k] != v for k, v in RECIPE.items())):
                raise ValueError(f"Training configuration mismatch at {rid}")
            audit(r, path)
            arms.append(r)
            evidence["audited"].append(rid)
        if len(arms) != 2:
            continue
        evidence["pairs"].append(pair(*arms))
        for r in arms:
            rid = r["run_id"]
            evidence["runs"][rid] = dict(r, metrics=compact(r["metrics"]))
            # Keep one consistently selected comparison in the portable repository.
            if r["method"] == "fields" and r["level"] == 3:
                (output/"fields").mkdir(exist_ok=True)
                shutil.copyfile(root/rid/"fields.png", output/"fields"/f"{rid}.png")
    for k in LEVELS:
        for eq in PARAMS:
            subset = [r for r in evidence["runs"].values() if r["pde"] == eq and r["level"] == k]
            evidence["shared_cost"].extend(shared_cost(subset))
    evidence["complete"] = len(evidence["pairs"]) == 36 and not evidence["pending"]
    return evidence


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def fmt(x):
    return "undefined" if x is None else f"{x:.4f}"


def render(result, output):
    pairs = result["pairs"]
    dump(output/"results.json", result)
    write_csv(output/"paired.csv",
              ["pde", "level", "method", "seed", "split", "metric", "scratch", "pretrained",
               "difference", "gain"],
              (dict(pde=p["pde"], level=p["level"], method=p["method"], seed=p["seed"],
                    split=s, metric=name, **entry)
               for p in pairs for s in ("val", *SPLITS) for name, entry in p[s].items()))
    write_csv(output/"cost.csv", ["run_id", "timer", "cap", "epoch", "seconds", "validation"],
              result["shared_cost"])
    write_csv(output/"persistence.csv", ["pde", "level", "split", "mean", "terminal"],
              (dict(pde=eq, level=k, split=s, mean=m[s]["mean"], terminal=m[s]["terminal"])
               for key, m in result["persistence"].items() for eq, k in [key.split("-")]
               for s in SPLITS))
    lines = ["# Phase I results", "",
             f"**{len(result['audited'])}/72 audited runs · {len(pairs)}/36 matched pairs**", "",
             "Complete matrix." if result["complete"] else
             "Incomplete matrix. Only pairs with both 20-epoch runs and audited test results appear below.",
             "", "[Design](../../EXPERIMENT_DESIGN.md) · [Paired errors and gains](paired.csv) · "
             "[Equal-time validation](cost.csv) · [Full evidence and pending IDs](results.json)", "",
             "## Joint holdout", "",
             "Each estimate averages 512 trajectories, 19 future steps and all state channels. "
             "Positive gain favors pretraining. Response columns show scratch → pretrained. "
             "A response error of 1 matches a predictor insensitive to the chosen coefficient. "
             "All comparisons use one training seed.", ""]
    if result["complete"]:
        forecasts = [p["test_both"]["mean"] for p in pairs]
        responses = [m for p in pairs for key,m in p["test_both"].items() if key.startswith("response.")]
        for name, group in (("forecast", forecasts), ("coefficient-response", responses)):
            deltas = [e["difference"] for e in group if e["difference"] is not None]
            lines.append(f"- For {name} error, scratch was lower in **{sum(d<0 for d in deltas)}** "
                         f"and pretraining was lower in **{sum(d>0 for d in deltas)}** "
                         f"of {len(deltas)} defined comparisons.")
        lines += ["", "AD denotes advection–diffusion, WAV the damped wave and CH Cahn–Hilliard. "
                  "The number gives the count of varying coefficients.", ""]
    if pairs:
        lines.extend(["| Dataset | Method | Scratch | Pretrained | Gain (%) | Response by axis |",
                      "|---|---|---:|---:|---:|---|"])
        for p in pairs:
            metrics = p["test_both"]
            mean = metrics["mean"]
            responses = ", ".join(f"{key.split('.')[1]} {fmt(m['scratch'])} → {fmt(m['pretrained'])}"
                                  for key, m in metrics.items() if key.startswith("response."))
            lines.append(f"| {LABEL[p['pde']]}-{p['level']} | {p['method']} | {fmt(mean['scratch'])} | "
                         f"{fmt(mean['pretrained'])} | {fmt(mean['gain'])} | {responses} |")
        lines += ["", "See the [paper](../../paper/main.pdf) for rollout curves and transfer plots."]
    else:
        lines.append("No complete paired comparisons yet.")
    lines += ["", "## Parameter-blind persistence", "",
              "Repeat frame zero for all future steps. The table reports mean relative L2. "
              "[CSV including terminal errors](persistence.csv).", "",
              "| Dataset | New IC | New coefficients | Joint holdout |",
              "|---|---:|---:|---:|"]
    for key, m in result["persistence"].items():
        eq, k = key.split("-")
        lines.append(f"| {LABEL[eq]}-{k} | " + " | ".join(fmt(m[s]["mean"]) for s in SPLITS) + " |")
    lines += ["", "## Evidence and limitations", "",
              "The JSON includes per-IC errors and response sums, channel and time curves, failure rates, "
              "invariant drift, model sizes and cumulative training costs. Individual trajectory scores and all "
              "field snapshots remain in local run directories. Once eight runs finish on a dataset, the "
              "cost CSV compares validation at the shortest full training time on that dataset. "
              "Empty cells denote unavailable scores. Estimates describe interpolation under one recipe.", ""]
    for path in sorted((output/"fields").glob("*.png")):
        if path.stem in result["runs"]:
            lines.append(f"- [{path.stem} field comparison](fields/{path.name})")
    (output/"README.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=OUTPUT)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--baseline", type=Path, default=Path("runs/persistence"))
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--paper", action="store_true")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = collect(args.runs, args.data, args.baseline, args.output)
    if args.require_complete and not result["complete"]:
        parser.error("Incomplete Phase I matrix")
    render(result, args.output)
    wave = load_split(args.data/"vary3", "wave", "test_both")["states"]
    wave_figure(wave[0, :, 0], wave[1, :, 0], args.output.parent/"wave_response.png")
    print(f"Phase I: {len(result['pairs'])}/36 paired comparisons", flush=True)
    if args.paper:
        subprocess.run([sys.executable, "paper/generate.py", "--report", str(args.output)], check=True)
        subprocess.run(["latexmk", "-cd", "-pdf", "-halt-on-error", "-interaction=nonstopmode",
                        "paper/main.tex"], check=True, stdout=subprocess.DEVNULL)
        log = Path("paper/main.log").read_text(errors="replace")
        if "undefined references" in log or "undefined citations" in log:
            raise ValueError("Check cross-references in paper/main.log")


if __name__ == "__main__":
    main()
