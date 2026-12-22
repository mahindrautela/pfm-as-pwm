import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import training as tr
from model import build
from sweep import expand


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(3)
    yield
    torch.set_num_threads(old)


def test_matrices():
    jobs = expand()
    assert len(jobs) == len({job["run_id"] for job in jobs}) == 72
    assert {job["seed"] for job in jobs} == {0}
    for k in (1, 2, 3):
        assert len(expand(k)) == 24
        assert len(expand(k, "wave")) == 8
        pair = expand(k, "wave", "fields")
        assert [j["init"] for j in pair] == ["scratch", "pretrained"]
        assert expand(k, "wave", "fields", "scratch") == pair[:1]
        assert set(j["run_id"] for j in expand(k, frozen=True)).isdisjoint(j["run_id"] for j in jobs)


def test_order():
    def sample(seed, epoch):
        batches = tr.loader(range(19456), seed, epoch, 8, "cpu")
        return torch.cat(list(batches))
    order = sample(0, 1)
    torch.randn(333)
    assert torch.equal(order, sample(0, 1))
    assert not torch.equal(order, sample(0, 2))
    assert not torch.equal(order, sample(1, 1))
    assert torch.equal(order.sort().values, torch.arange(19456))


def test_schedule_every_update():
    opt = torch.optim.AdamW([nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = tr.scheduler_for(opt, tr.RECIPE)
    lr = []
    for i in range(6080):
        lr.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    np.testing.assert_allclose(lr[:304], np.arange(1, 305)/304)
    assert lr[-1] == pytest.approx(0.1)
    assert np.all(np.diff(lr[303:]) < 0)


@pytest.mark.parametrize("method", ["fields", "adaln", "additive", "controlnet"])
def test_optimizer_groups(method):
    model, _ = build("wave", method, "scratch", 0)
    opt = tr.optimizer_for(model, tr.RECIPE)
    assignment = {id(p): (g["lr"], g["weight_decay"]) for g in opt.param_groups for p in g["params"]}
    for name, param in model.named_parameters():
        lr, wd = assignment[id(param)]
        assert lr == (1e-4 if name.startswith(("base.", "copy_blocks.")) else 3e-4)
        assert wd == (0 if name.endswith("bias") or "norm" in name else 0.01)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Sequential(nn.Dropout(.1), nn.Linear(2, 1))

    def step(self, x, mu):
        return self.base(x)


def test_epoch_and_rng_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "flops_per_example", lambda m: 1)
    cfg = dict(tr.RECIPE, device="cpu", accumulation=8, precision="fp32")
    spec = {"config": cfg}
    model = Tiny()
    dataset = torch.utils.data.TensorDataset(torch.randn(19456, 2), torch.ones(19456), torch.randn(19456, 1))
    opt = tr.optimizer_for(model, cfg)
    sch = tr.scheduler_for(opt, cfg)
    def epoch(i):
        row = tr.train_epoch(model, tr.loader(dataset, 0, i, 8, "cpu"), cfg, opt, sch)
        assert row["updates"] == 304 and row["examples"] == 19456
        return row["train_loss"]
    epoch(1)
    ck = tmp_path/"last.pt"
    tr.save(ck, spec, model, opt, sch, [{"epoch": 1}], 1)
    loss = epoch(2)
    expected = model.base[1].weight.detach().clone()
    with pytest.raises(ValueError, match="mismatch"):
        tr.restore(ck, dict(spec, mismatch=True), model)
    assert tr.restore(ck, spec, model, opt, sch) == ([{"epoch": 1}], 1)
    assert epoch(2) == loss
    assert torch.equal(model.base[1].weight, expected)


def test_full_loop_and_resume(tmp_path, monkeypatch):
    # Exercise file state transitions with stubbed epoch compute, never write real results.
    class Stub(Tiny):
        def counts(self):
            return {"total": 3, "added": 0, "trainable": 3}
    monkeypatch.setattr(tr, "build", lambda *a: (Stub(), {}))
    monkeypatch.setattr(tr, "Transitions", lambda *a: range(19456))
    def train(model, batches, cfg, opt, sch):
        for i in range(304):
            opt.step()
            sch.step()
        return dict(examples=19456, updates=304, seconds=10., gpu_seconds=None, peak_bytes=None,
                    flops=10, train_loss=0.)
    monkeypatch.setattr(tr, "train_epoch", train)
    values = iter([float("inf"), 5., 4., 4., KeyboardInterrupt()] + [6.]*16)
    def val(*a):
        v = next(values)
        if isinstance(v, BaseException):
            raise v
        return v
    monkeypatch.setattr(tr, "validation_error", val)
    monkeypatch.setattr(tr, "evaluate", lambda *a: {k: {} for k in ("val", "test_ic", "test_param", "test_both")})
    cfg = dict(tr.RECIPE, device="cpu", fingerprint="stub", code="temporary-test", precision="fp32")
    job = expand(1, "wave", "additive", init="scratch")[0]
    args = (tmp_path, tmp_path, None)
    with pytest.raises(KeyboardInterrupt):
        tr.run_one(job, cfg, *args)
    with pytest.raises(ValueError, match="mismatch"):
        tr.run_one(job, dict(cfg, fingerprint="different"), *args, resume=True)
    tr.run_one(job, cfg, *args, resume=True)
    run = json.loads((tmp_path/job["run_id"]/"summary.json").read_text())
    assert run["best_epoch"] == 3 and len(run["history"]) == 20
    assert run["history"][-1]["updates"] == 6080
    assert run["history"][-1]["examples"] == 389120
    # A fully populated summary and checkpoint are checked in the integration tests.
    with pytest.raises(ValueError, match="mismatch"):
        tr.run_one(job, dict(cfg, code="different"), *args, resume=True)
