"""Reject inconsistent training budgets, test coverage and checkpoint provenance."""
import json
import math
from pathlib import Path
import torch

from evaluate import PARAMS
from variation import RANK, SIZES
from weights import COMMIT, SHA256


def read(path):
    return Path(path).read_text(encoding="utf-8")


def audit(run, directory=None):
    cfg = run["config"]
    if not run["complete"] or run.get("smoke") or run["seed"] != 0:
        raise ValueError("Expected a completed seed-zero training run")
    level = run["level"]
    active = sorted(RANK[run["pde"]][:level])
    if level not in (1, 2, 3) or cfg["active"] != active or cfg["split_sizes"] != SIZES:
        raise ValueError("Incorrect dataset or split sizes")
    if not cfg["code"] or not cfg["fingerprint"] or cfg["upstream"] != COMMIT:
        raise ValueError("Missing or incorrect provenance")
    w = run["weights"]
    if w["init"] != run["init"] or w["active_adapters"] or w["morph_commit"] != COMMIT:
        raise ValueError("Mismatched model initialization")
    if run["init"] == "pretrained":
        if w["sha256"] != SHA256 or w["missing"] or w["unexpected"]:
            raise ValueError("Wrong or incomplete foundation model")
    elif run["init"] != "scratch" or "sha256" in w:
        raise ValueError("Unexpected scratch weights")
    history = run["history"]
    if (cfg["epochs"], cfg["effective_batch"], cfg["warmup"], cfg["updates_per_epoch"],
            len(history)) != (20, 64, 304, 304, 20):
        raise ValueError("Incorrect Phase I training budget")
    previous = {"seconds": 0., "gpu_seconds": 0.}
    for i, h in enumerate(history, 1):
        if (h["epoch"], h["updates"], h["examples"]) != (i, 304*i, 19456*i):
            raise ValueError(f"Incorrect training budget at epoch {i}")
        for key in (["seconds"] if cfg["device"] == "cpu" else previous):
            if not math.isfinite(h[key]) or h[key] <= previous[key]:
                raise ValueError(f"Invalid {key} at epoch {i}")
            previous[key] = h[key]
        if h["nonfinite_validation"] != (h["val_error"] is None):
            raise ValueError("Invalid validation failure flag")
        if h["val_error"] is not None and not math.isfinite(h["val_error"]):
            raise ValueError("Nonfinite validation error must be marked")
    best = min((h for h in history if h["val_error"] is not None),
               key=lambda h: h["val_error"], default=None)
    if not best or best["epoch"] != run["best_epoch"]:
        raise ValueError("Invalid best epoch")
    if set(run["metrics"]) != set(SIZES) - {"train"}:
        raise ValueError("Missing held-out split")
    for split, metric in run["metrics"].items():
        rows = metric["trajectories"]
        n = 8 if split == "val" else 16
        if (len(rows) != SIZES[split] or len(metric["by_ic"]) != n or len(metric["curve"]) != 19
                or len({(r["ic_id"], r["param_id"]) for r in rows}) != len(rows)):
            raise ValueError(f"Incomplete coverage for {split}")
        if split in ("test_param", "test_both"):
            response = metric["response"]
            if set(response) != {PARAMS[run["pde"]][i] for i in active}:
                raise ValueError("Incorrect active axes")
            for name, score in response.items():
                if score["pairs"] != n * 2**(level-1) or not score["denominator"] > 0:
                    raise ValueError("Incorrect response coverage")
                for k in ("numerator", "denominator"):
                    values = [row["response"][name][k] for row in metric["by_ic"]]
                    if None in values:
                        if score[k] is not None:
                            raise ValueError("Nonfinite response hidden")
                    elif not math.isclose(sum(values), score[k], rel_tol=1e-10):
                        raise ValueError("Inconsistent per-IC response totals")
    if directory is not None:
        path = Path(directory)
        metadata = json.loads(read(path / "config.json"))
        spec = dict(metadata, **json.loads(read(path / "model.json")))
        if (any(run[k] != v for k, v in spec.items())
                or json.loads(read(path / "history.json")) != history
                or json.loads(read(path / "metrics.json")) != run["metrics"]):
            raise ValueError("On-disk logs disagree with summary")
        for tag, epoch in (("best", run["best_epoch"]), ("last", 20)):
            state = torch.load(path / f"{tag}.pt", map_location="cpu", weights_only=True)
            if (state["history"] != history[:epoch] or state["spec"] != spec
                    or state["best_epoch"] != run["best_epoch"]
                    or state["scheduler"]["last_epoch"] != epoch*304
                    or not all(state[k] for k in ("rng", "model", "optimizer"))):
                raise ValueError(f"Invalid {tag} checkpoint")
