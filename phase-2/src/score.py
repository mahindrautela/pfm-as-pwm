"""One-step and autoregressive errors, pooled over pixels and times per physical channel."""
import numpy as np
import torch

from plan import PROTOCOL, TRAIN, TEST, data, test_root, dump, digest
import thermal


@torch.inference_mode()
def forecasts(model, states, mu, stats, device, bf16):
    """Standardize observed inputs. The rollout loop only sees the first frame."""
    mean = np.asarray(stats["state_mean"],"f4")[:,None,None]
    scale = np.asarray(stats["state_std"],"f4")[:,None,None]
    cond = torch.from_numpy(((mu-stats["mu_mean"])/stats["mu_std"]).astype("f4")).to(device)
    start = torch.from_numpy((states[:,0]-mean)/scale).to(device)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
        x = start
        rollout = []
        for _ in range(19):
            thermal.checkpoint()
            x = model.step(x,cond).float()
            rollout.append(x)
        direct = [rollout[0]]
        for t in range(1,19):
            thermal.checkpoint()
            observed = torch.from_numpy((states[:,t]-mean)/scale).to(device)
            direct.append(model.step(observed,cond).float())
    return [torch.stack(xs,dim=1).cpu().numpy()*scale+mean for xs in (direct,rollout)]


def squared_errors(prediction, target):
    # Preserve trajectory and channel dimensions in the evidence for independent reduction.
    if prediction.shape != target.shape or prediction.ndim != 5:
        raise ValueError("Unexpected prediction dimensions")
    residual = np.subtract(prediction,target,dtype=np.float64)
    np.square(residual,out=residual)
    return residual.sum(axis=(1,3,4),dtype=np.float64)


def reduce_errors(sums, pixels):
    if not np.isfinite(sums).all() or (sums<0).any():
        raise FloatingPointError("Invalid score. No test samples have been excluded.")
    return np.sqrt(sums.sum(axis=0)/(len(sums)*pixels))


def score(model, job, stats, info, folder, epoch, ck_hash):
    rows = data.load_split(test_root(job["level"]),job["pde"],"test")
    states = rows["states"]
    if len(states)!=512 or states.shape[1]!=20:
        raise ValueError("Incomplete test set")
    model.eval()
    channels = states.shape[2]
    sums = np.empty((2,len(states),channels),dtype="f8")
    index = np.flatnonzero((rows["ic_id"] == PROTOCOL["appendix"]["ic_id"]) &
                           (rows["param_id"] == PROTOCOL["appendix"]["parameter_id"])).item()
    batch = TRAIN["eval_batch"]
    for offset in range(0,len(states),batch):
        group = slice(offset,offset+batch)
        y = states[group]
        predictions = forecasts(model, y, rows["mu"][group], stats,
                                info["device"],info["precision"]=="bf16")
        if not np.array_equal(predictions[0][:,0],predictions[1][:,0]):
            raise ValueError("First forecasts differ or contain nonfinite values")
        for i,prediction in enumerate(predictions):
            sums[i,group] = squared_errors(prediction,y[:,1:])
        if offset <= index < offset+batch:
            example = np.concatenate((states[index,:1],predictions[1][index-offset]))
    pixels = 19*128*128
    values = {name:reduce_errors(s,pixels).tolist() for name,s in zip(TEST["metrics"],sums,strict=True)}
    artifact = folder/f"epoch-{epoch:02}.npz"
    tmp = artifact.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, squared_errors=sums, rollout=example, ground_truth=states[index])
    tmp.replace(artifact)
    result = dict(epoch=epoch,checkpoint_sha256=ck_hash,arrays_sha256=digest(artifact),
                  samples=len(states), elements_per_channel=len(states)*pixels,
                  sum_squared_errors=sums.sum(axis=1).tolist(), **values)
    dump(artifact.with_suffix(".json"),result)
    return result
