"""Use small, artificial records to exercise the Phase I release checks."""
from copy import deepcopy

import pytest
import torch

from audit import audit
from evaluate import PARAMS
from report import pair, compare, shared_cost
from sweep import expand
from training import dump, RECIPE
from variation import RANK, SIZES
from weights import COMMIT, SHA256


def fixture_run(job):
    k = job["level"]
    axes = sorted(RANK[job["pde"]][:k])
    pretrained = job["init"] == "pretrained"
    w = dict(morph_commit=COMMIT, init=job["init"], active_adapters=0)
    if pretrained:
        w.update(sha256=SHA256, missing=[], unexpected=[])
    cfg = dict(RECIPE, code="test", fingerprint="test", upstream=COMMIT, active=axes,
               split_sizes=SIZES, updates_per_epoch=304, device="mps")
    history = [dict(epoch=i, updates=i*304, examples=i*19456, val_error=1/i,
                    seconds=i*10, gpu_seconds=i*9, nonfinite_validation=False)
               for i in range(1,21)]
    metrics = {}
    for split,size in SIZES.items():
        if split == "train":
            continue
        n = 8 if split == "val" else 16
        err = .3 if pretrained else .4
        m = dict(mean=err, terminal=err, curve=[err]*19, channel_mean=[err],
                 deranged_mean=.6, degradation=.6-err, failure_rate=0, deranged_failure_rate=0,
                 trajectories=[dict(ic_id=i%n, param_id=i//n) for i in range(size)],
                 by_ic=[dict(ic_id=i) for i in range(n)], invariants={})
        if split in ("test_both", "test_param"):
            def responses(count):
                return {PARAMS[job["pde"]][j]: dict(numerator=err**2*count, denominator=count,
                        r=err, pairs=count*2**(k-1)) for j in axes}
            m["response"] = responses(n)
            for ic in m["by_ic"]:
                ic["response"] = responses(1)
        metrics[split] = m
    return dict(job, config=cfg, counts={"total": 7}, weights=w, complete=True,
                history=history, best_epoch=20, metrics=metrics)


@pytest.mark.parametrize("level", [1, 2, 3])
def test_pair_requires_complete_response_edges(level):
    a,b = map(fixture_run, expand(level,"ch","fields"))
    audit(a)
    audit(b)
    assert pair(a,b)["test_both"]["mean"]["gain"] == pytest.approx(25)
    b["metrics"]["test_both"]["response"]["a"]["pairs"] -= 1
    with pytest.raises(ValueError, match="coverage"):
        audit(b)
    b["config"]["fingerprint"] = "different"
    with pytest.raises(ValueError, match="matched"):
        pair(a,b)


def test_checkpoint_consistency(tmp_path):
    job = expand()[0]
    run = fixture_run(job)
    metadata = dict(job, config=run["config"])
    model = dict(counts=run["counts"], weights=run["weights"])
    for name, record in (("config",metadata), ("model",model), ("metrics",run["metrics"]),
                         ("history",run["history"])):
        dump(tmp_path/f"{name}.json", record)
    state = dict(spec=dict(metadata, **model), best_epoch=20, history=run["history"],
                 model={"x": 1}, scheduler={"last_epoch": 6080}, optimizer={"lr": .1}, rng={"s": 1})
    for name in ("best", "last"):
        torch.save(state, tmp_path/f"{name}.pt")
    audit(run,tmp_path)
    state["scheduler"]["last_epoch"] -= 1
    torch.save(state, tmp_path/"last.pt")
    with pytest.raises(ValueError, match="last checkpoint"):
        audit(run,tmp_path)


def test_transfer_and_cost_controls():
    assert compare(0,1)["gain"] is None
    assert compare(.5,1)["gain"] == -100
    assert compare(None,1)["gain"] is None
    runs = list(map(fixture_run,expand(1,"advdiff")))
    for row in runs[0]["history"]:
        row["gpu_seconds"] *= 2
    assert not shared_cost(runs[:-1])
    result = shared_cost(runs)
    assert result[0]["epoch"] == 10 and result[-1]["epoch"] == 20
    bad = deepcopy(runs[0])
    bad["history"][2]["examples"] -= 1
    with pytest.raises(ValueError, match="budget"):
        audit(bad)
    bad = deepcopy(runs[1])
    bad["best_epoch"] = 1
    with pytest.raises(ValueError, match="best epoch"):
        audit(bad)
