"""Visualize paired gains, response error, shuffled inputs and computational cost."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


def panels(result, equations, methods, target):
    cells = {(p["pde"],p["level"],p["method"]): p for p in result["pairs"]}
    keys = [(eq,k) for eq in equations for k in (1,2,3)]
    labels = [f"{equations[eq]}-{k}" for eq,k in keys]
    matrix = np.full((9,4), np.nan)
    shift = matrix.copy()
    fig, axes = plt.subplots(2,2,figsize=(7,6),layout="constrained")
    response_ax = axes[1,0]
    cost_ax = axes[1,1]
    finite = lambda value: value if value is not None else np.nan
    for col, name in enumerate(methods):
        for row, (eq,k) in enumerate(keys):
            pair = cells.get((eq,k,name))
            if pair is None:
                continue
            metrics = pair["test_both"]
            matrix[row,col] = finite(metrics["mean"]["gain"])
            shift[row,col] = finite(metrics["degradation"]["pretrained"])
            color = plt.get_cmap("tab10")(col)
            for axis, entry in metrics.items():
                if axis.startswith("response."):
                    response_ax.scatter(finite(entry["scratch"]),finite(entry["pretrained"]),
                                        s=13,alpha=.8,color=color)
            for a, rid in enumerate(pair["ids"]):
                h = result["runs"][rid]["history"][-1]
                elapsed = h.get("gpu_seconds") or h["seconds"]
                cost_ax.scatter(elapsed/60, finite(metrics["mean"][("scratch","pretrained")[a]]),
                                marker="o" if a else "s", s=13, alpha=.8, color=color)
    for ax, arr, heading, precision in zip(axes[0], [matrix, shift],
            ["A   Forecast gain (%)", "B   Shuffled minus correct error"], [1,2]):
        ax.set_title(heading, loc="left", weight="bold")
        limit = max([abs(x) for x in arr.flat if np.isfinite(x)] + [1e-7])
        ax.imshow(arr, aspect="auto", cmap="RdBu", norm=TwoSlopeNorm(0, -limit, limit))
        ax.set_xticks(range(4), methods.values())
        ax.set_yticks(range(9), labels)
        for i,j in np.ndindex(arr.shape):
            v = arr[i,j]
            ax.text(j,i, f"{v:.{precision}f}" if np.isfinite(v) else "–", va="center", ha="center",
                    color="white" if abs(v)>.55*limit else "#1f283a", fontsize=7)
    response_ax.set_title("C   Coefficient response",loc="left", weight="bold")
    response_ax.set(xlabel="Scratch response error",ylabel="Pretrained response error")
    limit = max(response_ax.get_xlim()[1],response_ax.get_ylim()[1],1.05)
    response_ax.plot([0,limit],[0,limit],"--",lw=1,color="#4e6372")
    response_ax.axhline(1,ls=":",lw=1,color="#4e6372")
    response_ax.set(xlim=(0,limit),ylim=(0,limit))
    cost_ax.set_title("D   Training cost",loc="left", weight="bold")
    cost_ax.set(xlabel="Training time (minutes)",ylabel="Test C error")
    for i,name in enumerate(methods.values()):
        cost_ax.scatter([],[],s=12,color=plt.get_cmap("tab10")(i), label=name)
    cost_ax.legend(fontsize=6, frameon=False)
    fig.savefig(Path(target)/"diagnostics.pdf")
    plt.close(fig)


def convergence(result, target):
    """Every epoch has the same 36 pairs, with no run excluded by checkpoint selection."""
    curves = []
    for metric in ("train_loss", "val_error"):
        curves.append(np.array([[[h[metric] for h in result["runs"][rid]["history"]]
                                 for rid in p["ids"]] for p in result["pairs"]], dtype=float))
    steps = np.arange(1,21)
    fig, axes = plt.subplots(1, 3, figsize=(6.65, 2.43), layout="constrained")
    colors = ("#1f5a91", "#b54a22")
    for i, (ax, values) in enumerate(zip(axes[:2],curves)):
        for a, arm in enumerate(("Scratch","Pretrained")):
            lo, med, hi = np.percentile(values[:,a,:], [25,50,75], axis=0)
            ax.fill_between(steps, lo, hi, alpha=.13, color=colors[a], linewidth=0)
            ax.plot(steps, med, color=colors[a], label=arm, lw=1.6)
        ax.set_title(("Training MSE","Validation rollout error")[i], loc="left", weight="bold")
    axes[0].set_yscale("log")
    axes[0].legend(frameon=False,fontsize=7)
    axes[2].set_title("Pretraining wins", loc="left", weight="bold")
    for i, (values, metric) in enumerate(zip(curves,("Train","Validation"))):
        valid = np.isfinite(values).all(axis=1)
        y = (values[:,1,:] < values[:,0,:]).sum(axis=0).astype(float)
        y[~valid.all(axis=0)] = np.nan
        axes[2].plot(steps,y,color=("#52775c","#764981")[i], label=metric, lw=1.5, marker=".",ms=4)
    axes[2].set_ylim(-1,len(result["pairs"])+1)
    axes[2].legend(frameon=False,fontsize=7)
    for ax in axes:
        ax.set(xticks=[1,5,10,15,20],xlabel="Epoch", xlim=(.7,20.3))
        ax.grid(axis="y",alpha=.2)
    fig.savefig(Path(target)/"learning.pdf")
    fig.savefig(Path(target)/"learning.png",dpi=185)
    plt.close(fig)
