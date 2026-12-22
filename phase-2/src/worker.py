"""Run one immutable arm. Checkpoint after every epoch, score the fixed milestones."""
import argparse
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import Dataset

from plan import (RUNS, REPORTS, SHARED, TRAIN, digest, load, dump, data, jobs,
                  train_root, test_root, source_digest)
import thermal
import training
from model import build, use_depth_one_conv
from score import score
from weights import resolve, SHA256, COMMIT


class Subset(Dataset):
    def __init__(self, split, indices, stats):
        self.indices = indices
        self.states = torch.from_numpy(split["states"])
        self.mu = torch.tensor((split["mu"]-stats["mu_mean"])/stats["mu_std"],dtype=torch.float32)
        self.mu_mean = stats["mu_mean"]
        self.mean = torch.tensor(stats["state_mean"])[:,None,None]
        self.scale = torch.tensor(stats["state_std"])[:,None,None]

    def __len__(self):
        return 19*len(self.indices)

    def __getitem__(self,index):
        row,t = divmod(index,19)
        i = self.indices[row]
        y = (self.states[i,t:t+2]-self.mean)/self.scale
        return y[0],self.mu[i],y[1]


def recipe(job):
    return dict(TRAIN,native_lr=TRAIN["peak_lr"],new_lr=TRAIN["peak_lr"],
                min_lr_ratio=TRAIN["final_lr_ratio"],warmup=job["warmup"],
                updates_per_epoch=job["updates_per_epoch"])


def train_epoch(model, dataset, job, epoch, opt, sched, info):
    batch = TRAIN["batch_size"]
    batches = training.loader(dataset,job["seed"],epoch,batch,info["device"])
    model.train()
    loss_sum = torch.zeros((),device=info["device"])
    start = time.monotonic()
    examples = updates = 0
    for x,mu,target in batches:
        thermal.checkpoint()
        x,mu,target = (item.to(info["device"]) for item in (x,mu,target))
        opt.zero_grad(set_to_none=True)
        with torch.autocast(info["device"], dtype=torch.bfloat16, enabled=info["precision"]=="bf16"):
            out = model.step(x,mu)
        loss = (out.float()-target).square().mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),TRAIN["clip"])
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite gradients")
        opt.step()
        sched.step()
        loss_sum += loss.detach()*len(x)
        examples += len(x)
        updates += 1
    training.synchronize(info["device"])
    if (examples!=19*job["trajectories"] or updates!=job["updates_per_epoch"] or
            sched.last_epoch!=epoch*updates or not torch.isfinite(loss_sum)):
        raise ValueError("Epoch budget or training loss invalid")
    return dict(epoch=epoch,examples=examples,updates=updates,train_mse=loss_sum.item()/examples,
                seconds=time.monotonic()-start)


def arm(job,device,code,design_hash):
    torch.set_num_threads(4)
    if device=="mps":
        thermal.enable(RUNS)
    if source_digest()!=code or digest(REPORTS/"design.json")!=design_hash:
        raise RuntimeError("Source or sampling design changed during execution")
    info = training.machine(device)
    seed,k,eq = job["seed"],job["level"],job["pde"]
    design = load(REPORTS/"design.json")
    task = design["tasks"][job["task"]]
    if (data.fingerprint(train_root(k),eq)!=task["training"] or
            data.fingerprint(test_root(k),eq)!=task["test"]):
        raise ValueError("Data fingerprint mismatch")
    stats = task["stats"][str(job["percent"])]
    train = data.load_split(train_root(k),eq,"train")
    dataset = Subset(train,design["order"][:job["trajectories"]],stats)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ckpt = resolve(directory=SHARED/"deps",offline=True) if job["init"]=="pretrained" else None
    model, weights = build(eq,job["method"],job["init"],seed,ckpt,False)
    if weights["morph_commit"]!=COMMIT or weights.get("sha256")!=(SHA256 if ckpt else None):
        raise ValueError("Weight provenance mismatch")
    if device=="mps":
        use_depth_one_conv(model)
    model.to(device)
    cfg = recipe(job)
    opt = training.optimizer_for(model,cfg)
    if {group["lr"] for group in opt.param_groups}!={TRAIN["peak_lr"]}:
        raise ValueError("Inconsistent peak learning rate")
    sched = training.scheduler_for(opt,cfg)
    folder = RUNS/job["id"]
    folder.mkdir(exist_ok=True)
    spec = dict(job=job,code=code,design=design_hash,config=dict(cfg,**info),
                stats=stats,weights=weights,counts=model.counts())
    meta = folder/"config.json"
    if meta.exists() and load(meta)!=spec:
        raise ValueError("Existing run does not match the requested recipe")
    dump(meta,spec)
    last = folder/"last.pt"
    history = []
    if last.exists():
        history,_ = training.restore(last,spec,model,opt,sched)
        if sched.last_epoch != len(history)*job["updates_per_epoch"]:
            raise ValueError("Invalid scheduler state")
    for epoch in range(len(history)+1,TRAIN["epochs"]+1):
        row = train_epoch(model,dataset,job,epoch,opt,sched,info)
        history.append(row)
        # Commit milestone weights before the resume pointer. An interruption
        # between these writes replays this epoch from its previous boundary.
        if epoch in job["score_epochs"]:
            path = folder/f"epoch-{epoch:02}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save(dict(spec=spec,epoch=epoch,model=model.state_dict()),tmp)
            tmp.replace(path)
        training.save(last,spec,model,opt,sched,history,None)
        dump(folder/"history.json",history)
        print(job["id"],"epoch",epoch,"updates",row["updates"],"seconds",round(row["seconds"],1),flush=True)
    dump(folder/"history.json",history)
    del opt,sched
    # Evaluate only after final training, so test forwards cannot affect the RNG stream.
    results = []
    for epoch in job["score_epochs"]:
        thermal.checkpoint()
        path = folder/f"epoch-{epoch:02}.pt"
        state = torch.load(path,map_location="cpu",weights_only=True)
        if state["spec"]!=spec or state["epoch"]!=epoch:
            raise ValueError("Incorrect milestone")
        model.load_state_dict(state["model"],strict=True)
        result = score(model,job,stats,info,folder,epoch,digest(path))
        results.append(result)
        print(job["id"],"evaluated epoch",epoch,flush=True)
    dump(folder/"summary.json",dict(**spec,history=history,results=results,complete=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("device",choices=["cpu","mps","cuda"])
    parser.add_argument("code")
    parser.add_argument("design")
    args = parser.parse_args()
    arm(next(j for j in jobs() if j["id"]==args.job),args.device,args.code,args.design)
