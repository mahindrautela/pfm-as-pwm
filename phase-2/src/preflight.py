"""Check full-resolution training and recovery on training rows only."""
import argparse
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import torch

from plan import SHARED, REPORTS, train_root, data, jobs, load, dump
from worker import recipe, Subset, train_epoch
from score import forecasts
import training
import thermal
from model import build, use_depth_one_conv
from weights import resolve


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="mps")
    device=p.parse_args().device
    if device=="mps":
        thermal.enable(REPORTS.parent/"runs"/"preflight")
    torch.set_num_threads(4)
    info=training.machine(device)
    job=next(j for j in jobs() if j["case"]==31 and j["percent"]==5 and j["init"]=="pretrained")
    rows=data.load_split(train_root(3),"wave","train")
    manifest=load(REPORTS/"design.json")
    ids=manifest["order"][:51]
    stats=manifest["tasks"]["wave-3"]["stats"]["5"]
    dataset=Subset(rows,ids,stats)
    cfg=recipe(job)
    weights=resolve(directory=SHARED/"deps",offline=True)
    def create():
        model,_=build("wave","adaln","pretrained",0,weights)
        if device=="mps":
            use_depth_one_conv(model)
        model.to(device)
        opt=training.optimizer_for(model,cfg)
        return model,opt,training.scheduler_for(opt,cfg)
    first=create()
    row=train_epoch(first[0],dataset,job,1,*first[1:],info)
    spec=dict(config=info)
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/"resume.pt"
        training.save(path,spec,*first,[row],None)
        restored=create()
        history,_=training.restore(path,spec,*restored)
        assert history==[row] and restored[-1].last_epoch==16
        def predict(triple):
            return forecasts(triple[0].eval(),rows["states"][ids[:2]],rows["mu"][ids[:2]],stats,
                             device,info["precision"]=="bf16")
        a=predict(first)
        b=predict(restored)
        for x,y in zip(a,b):
            assert np.isfinite(x).all()
            np.testing.assert_array_equal(x,y)
        continued=train_epoch(restored[0],dataset,job,2,*restored[1:],info)
        assert restored[-1].last_epoch==32
    print("MPS replay passed" if device=="mps" else "Replay passed",row,continued)
    dump(REPORTS/"preflight.json",dict(diagnostic_only=True,device=info,training_rows=len(ids),
                                        epochs=[row,continued],identical_replay=True))


if __name__=="__main__":
    main()
