import math
import numpy as np
import pytest
import torch

import plan
from score import forecasts, squared_errors, reduce_errors
from worker import Subset, recipe, train_epoch
import training


def test_design():
    jobs = list(plan.jobs())
    assert len(jobs)==len(set(j["id"] for j in jobs))==240
    assert sum(j["updates_per_epoch"]*25 for j in jobs)==694800
    assert sum(len(j["score_epochs"]) for j in jobs)==432
    assert plan.cases()[31]==(3,"wave","adaln")
    for s,p in zip(jobs[::2],jobs[1::2]):
        assert dict(s,init=p["init"],id=p["id"])==p
        assert s["score_epochs"]==([1,2,4,10,25] if s["percent"]==100 else [25])
    for j in jobs:
        cfg=recipe(j)
        assert cfg["new_lr"]==cfg["native_lr"]==5e-5
        assert training.multiplier(j["warmup"],cfg)==1.
        assert training.multiplier(25*j["updates_per_epoch"],cfg)==pytest.approx(.1)
    idx=plan.order()
    assert len(set(idx))==1024
    for n in plan.BUDGETS.values():
        assert len(set(i//32 for i in idx[:n]))==32 and len(set(i%32 for i in idx[:n]))==32


@pytest.mark.parametrize("k",[2,3])
def test_disjoint_holdouts(k):
    for pde in plan.PDE:
        d=plan.test_plan(pde,k)
        assert len(d["splits"]["test"]["mu"])==512
        assert d["active"]==sorted(plan.variation.RANK[pde][:k])


class Step(torch.nn.Module):
    def step(self,x,mu):
        return x+mu[:,0,None,None,None]


def test_feedback_and_units():
    y=np.zeros((2,20,2,3,3),dtype=np.float32)
    y[:,0]=5
    mu=np.ones((2,3))
    stats=dict(state_mean=[1,2],state_std=[2,4],mu_mean=[0]*3,mu_std=[1]*3)
    one,roll=forecasts(Step(),y,mu,stats,"cpu",False)
    np.testing.assert_array_equal(one[0,0,:,0,0],[7,9])
    np.testing.assert_array_equal(one[0,1,:,0,0],[2,4])
    np.testing.assert_array_equal(roll[0,-1,:,0,0],[43,81])
    y[:,1:]=np.nan
    poisoned,replayed=forecasts(Step(),y,mu,stats,"cpu",False)
    assert np.isnan(poisoned[:,1:]).all()
    np.testing.assert_array_equal(roll,replayed)


def test_pooled_rmse_and_failures():
    x=np.zeros((2,19,2,4,4))
    x[0,:,0]=2
    x[1,:,1]=10
    sums=squared_errors(x,np.zeros_like(x))
    np.testing.assert_allclose(reduce_errors(sums,19*16),np.sqrt([2,50]))
    sums[0,0]=np.nan
    with pytest.raises(FloatingPointError):
        reduce_errors(sums,19*16)


@pytest.mark.parametrize("pct",[5,10])
def test_no_dropped_examples(pct):
    job=next(j for j in plan.jobs() if j["percent"]==pct)
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base=torch.nn.Linear(2,2)
        def step(self,x,mu):
            return self.base(x)
    m=Tiny()
    cfg=recipe(job)
    opt=training.optimizer_for(m,cfg)
    sch=training.scheduler_for(opt,cfg)
    n=job["trajectories"]*19
    x=torch.randn(n,2)
    ds=torch.utils.data.TensorDataset(x,torch.randn(n,3),x)
    row=train_epoch(m,ds,job,1,opt,sch,dict(device="cpu",precision="fp32"))
    assert row["updates"]==math.ceil(n/64) and row["examples"]==n
