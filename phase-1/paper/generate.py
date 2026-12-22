"""Render the manuscript from the portable, audited Phase I evidence."""
import argparse
from hashlib import sha256
import json
import shutil
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"
FIGURES = HERE / "figures"
PDE = {"advdiff": "AD", "wave": "WAV", "ch": "CH"}
METHOD = {"fields": "Fields", "controlnet": "Copy", "adaln": "AdaLN", "additive": "Additive"}
COEFF = {"vx": "v_x", "vy": "v_y", "D": "D", "cx": "c_x", "cy": "c_y",
         "gamma": r"\gamma", "a": "a", "b": "b", "kappa": r"\kappa"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value, places=3):
    return "--" if value is None else f"{value:.{places}f}"


def save(name, lines):
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table(caption, label, columns, header, rows, wide=False):
    env = "table*" if wide else "table"
    return [r"\begin{" + env + ("}[t]" if label == "ref" else "}[!htbp]"), r"\centering\small",
            r"\caption{" + caption + r"}\label{tab:" + label + "}",
            r"\begin{tabular}{" + columns + r"}\toprule", header + r"\\\midrule",
            *[" & ".join(row) + r"\\" for row in rows],
            r"\bottomrule\end{tabular}", r"\end{" + env + "}"]


def reference(report, base):
    checks = load(base/"checks/summary.json")
    signals = load(base/"datasets.json")
    rows = []
    for eq, tag in PDE.items():
        for k in (1, 2, 3):
            key = f"{eq}-{k}"
            if signals[key]["fingerprint"] != report["datasets"][key]:
                raise ValueError("Solver and model data provenance disagree")
            signal = signals[key]["blind_response"]["test_both"]
            fields = [fmt(v["signal_rms"]) for v in signal.values()]
            if eq == "ch" and k == 2:
                fields.insert(1, "--")
            rows.append([f"{tag}-{k}", fmt(report["persistence"][key]["test_both"]["mean"]),
                         *fields, *(["--"]*(3-len(fields)))])
    save("reference", table(
        r"Test C persistence error $E_0$ and solver response RMS after channel standardization. "
        r"Columns 1--3 use physical vector order $(v_x,v_y,D)$, $(c_x,c_y,\gamma)$ or $(a,b,\kappa)$. "
        r"A dash denotes a fixed coefficient.", "ref", "lrrrr",
        r"Task & $E_0$ & 1 & 2 & 3", rows))
    smoke = load(base/"smoke.json")
    if not smoke["complete"] or len(smoke["cases"]) != 24:
        raise ValueError("Missing model smoke checks")
    counts = {(x["method"], x["pde"]): x["counts"] for x in smoke["cases"]}
    rows = []
    for method, name in METHOD.items():
        a, w = counts[method, "advdiff"], counts[method, "wave"]
        rows.append([name, *[f"{v:,}" for v in (a["total"], a["added"], w["total"], w["added"])]])
    save("counts", table("Trainable parameter counts. AD and CH share the scalar interface. "
                          "WAV uses an additional dynamic field. Added counts include any copied stack.",
                          "count", "lrrrr", "Route & Scalar total & Scalar added & WAV total & WAV added",
                          rows))
    largest = max(checks["mode_max_abs_error"].values())
    diff = checks["ch"]["max_relative_l2_8_vs_16"]
    def scientific(x):
        m, e = f"{x:.2e}".split("e")
        return "$" + m + r"\times10^{" + str(int(e)) + "}$"
    return {
        "referencefinding": (r"Table~\ref{tab:ref} gives persistence and signal sizes for all nine joint "
                             "holdouts. All 18 active coefficient responses have positive signal. "
                             "Repeating frame zero gives response error one on each axis."),
        "checkfinding": ("The largest analytic mode error was " + scientific(largest) +
                         ". The largest final relative discrepancy between eight and sixteen CH "
                         "substeps was " + scientific(diff) +
                         ". All 24 full-resolution smoke checks reduced the single-example loss and "
                         "reproduced the rollout after reloading weights and hiding the future frames. "
                         "Those checks assess implementation behavior only.")}


def label(pair):
    return f"{PDE[pair['pde']]}-{pair['level']}"


def response(pair):
    return {key.split(".")[1]: value for key, value in pair["test_both"].items()
            if key.startswith("response.")}


def findings(result):
    pairs = result["pairs"]
    count = len(pairs)
    status = (f"Results cover {count} of 36 pairs. "
              "The remaining comparisons are pending. " if count < 36 else "")
    if not count:
        return dict(abstractfinding="The solver data and controls are complete. Model comparisons are pending.",
                    resultfinding="The 36 comparisons await paired evaluations. We report a comparison only after both checkpoints have passed the audit.",
                    discussionfinding="The reference measurements establish that each selected contrast "
                                      "has a measurable signal. Whether the model reproduces it remains open.",
                    conclusionfinding="The effect of pretraining remains to be measured.",
                    costfinding="Matched time comparisons are pending.")
    forecasts = [p["test_both"]["mean"] for p in pairs]
    axes = [v for p in pairs for v in response(p).values()]
    def summary(entries):
        gains = [m["gain"] for m in entries if m["gain"] is not None]
        return (sum(g > 0 for g in gains), sum(g < 0 for g in gains), len(gains))
    fw, fl, fn = summary(forecasts)
    rw, rl, rn = summary(axes)
    blind = sum(v["pretrained"] is not None and v["pretrained"] < 1 for v in axes)
    total = len(axes)
    mismatch = sum(p["test_both"]["mean"]["difference"] is not None and
                   p["test_both"]["mean"]["difference"] > 0 and
                   any(m["difference"] is not None and m["difference"] <= 0
                       for m in response(p).values()) for p in pairs)
    text = (f"Pretraining reduced forecast error in {fw} of {fn} defined comparisons "
            f"and response error in {rw} of {rn} defined coefficient comparisons on Test C.")
    details = (f" Negative transfer occurred in {fl} forecast and {rl} response comparisons. "
               f"Of {count} forecast gains and {total} response gains, {count-fn} and {total-rn} "
               f"were undefined, respectively. The pretrained response error was below one "
               f"in {blind} of the {total} evaluated contrasts.")
    valid = [x["gain"] for x in forecasts if x["gain"] is not None]
    if valid:
        details += f" The median defined forecast gain was {median(valid):.1f}" + r"\%."
    discrepancy = (f"In {mismatch} of the {count} pairs, pretraining lowered forecast error but "
                   "failed to lower at least one measured coefficient error. "
                   "The first comparison concerns state accuracy. The second concerns a difference "
                   "between two rollouts, so the two changes need not have the same sign.")
    methods = []
    for method, name in METHOD.items():
        subset = [p for p in pairs if p["method"] == method]
        if subset:
            w, _, n = summary([p["test_both"]["mean"] for p in subset])
            u, _, m = summary([v for p in subset for v in response(p).values()])
            if n and m:
                methods.append(f"{name} improved in {w}/{n} state and {u}/{m} response comparisons")
    control = [r["metrics"]["test_both"]["degradation"] for r in result["runs"].values()]
    valid_control = [x for x in control if x is not None]
    cost = (f"Shifting the coefficients increased Test C error in "
            f"{sum(x > 0 for x in valid_control)} of {len(valid_control)} models with defined changes. "
            f"Shared-time validation is available for {len(result['shared_cost'])//8} of nine tasks.")
    return dict(abstractfinding=status+text, resultfinding=status+text+details+
                r" Table~\ref{tab:matched} gives the individual results. " +
                ". ".join(methods) + ("." if methods else "") + r" Figures~\ref{fig:levels} and~\ref{fig:diagnostics} separate the tasks and conditioning routes.",
                discussionfinding=discrepancy, costfinding=cost,
                conclusionfinding=status+text+" These counts apply to the tested task sequence and seed.")


def plots(pairs, path):
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(6.55, 4.45), layout="constrained")
    for ax, (key, name) in zip(axes.flat, METHOD.items()):
        ax.set_title(name, loc="left", weight="bold")
        for i, pde in enumerate(PDE):
            cells = [p for p in pairs if p["method"] == key and p["pde"] == pde]
            for arm, style in [("scratch", "--"), ("pretrained", "-")]:
                data = {p["level"]: p["test_both"]["mean"][arm] for p in cells}
                ax.plot([1,2,3], [data.get(k, np.nan) for k in (1,2,3)], style,
                        color=["#006787","#a34823","#597a0e"][i], marker="o" if style=="-" else "s",
                        ms=3.5, lw=1.4, label=PDE[pde] if style=="-" else None)
        ax.set(xticks=[1,2,3], xlabel="Varying coefficients", ylabel="Test C error")
        ax.grid(axis="y", alpha=.23)
    axes[0,0].legend(frameon=False, fontsize=7)
    fig.savefig(path/"levels.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1,3,figsize=(6.6,2.15),layout="constrained")
    for ax, (eq, tag) in zip(axes, PDE.items()):
        ax.set_title(tag+"-3")
        for p in pairs:
            if p["level"] != 3 or p["pde"] != eq:
                continue
            for arm in ("scratch", "pretrained"):
                curve = [p["test_both"][f"step.{i}"][arm] for i in range(1,20)]
                ax.plot(range(1,20), curve, "-" if arm == "pretrained" else "--", lw=1.1,
                        color=plt.get_cmap("tab10")(list(METHOD).index(p["method"])),
                        label=METHOD[p["method"]] if arm == "pretrained" else None)
        ax.set(xticks=[1,5,10,15,19],xlabel="Forecast step",ylabel="Relative error")
        if ax.lines:
            ax.legend(fontsize=6, frameon=False)
    fig.savefig(path/"horizon.pdf")
    plt.close(fig)


def tables(result, report):
    pairs = result["pairs"]
    if not pairs:
        save("comparisons", [])
        save("supplement", [])
        return
    from diagnostics import panels, convergence
    plots(pairs, FIGURES)
    panels(result, PDE, METHOD, FIGURES)
    convergence(result, FIGURES)
    rows, extra, cost = [], [], []
    for p in pairs:
        name = [label(p), METHOD[p["method"]]]
        e = p["test_both"]["mean"]
        responses = [f"${COEFF[j]}$ {fmt(v['scratch'])}/{fmt(v['pretrained'])}"
                     for j,v in response(p).items()]
        rows.append(name+[fmt(e["scratch"]), fmt(e["pretrained"]), fmt(e["gain"],1),
                          r"\quad ".join(responses)])
        def both(entry):
            return "/".join(fmt(entry[arm]) for arm in ("scratch","pretrained"))
        extra.append(name+[both(p[s]["mean"]) for s in ("test_ic","test_param")] +
                     [both(p["test_both"][v]) for v in ("terminal","degradation","failure_rate")])
        time = {e["run_id"]:e for e in result["shared_cost"]}
        if p["ids"][0] in time:
            a,b = [time[r] for r in p["ids"]]
            cost.append(name+[fmt(a["cap"],1)] + [f"{r['epoch'] or '--'} / {fmt(r['seconds'],1)} / "
                        f"{fmt(r['validation'])}" for r in (a,b)])
    main = [r"\begin{figure*}[t]\centering\includegraphics[width=.94\linewidth]{figures/levels.pdf}",
            r"\caption{Joint-holdout error as coefficients are added. Solid lines and circles show "
            r"pretraining, dashed lines and squares show scratch. Missing comparisons have no marker.}"
            r"\label{fig:levels}\end{figure*}"]
    learning = [r"\begin{figure*}[t]\centering\includegraphics[width=\linewidth]{figures/learning.pdf}",
                r"\caption{One-step training loss on standardized states (log scale), free-running "
                r"validation error in physical units and the number of pairs favoring pretraining at each "
                r"epoch. Lines in the first two panels are medians across matched tasks and routes. "
                r"Shading shows the interquartile range across models. These are descriptive spreads, "
                r"not confidence intervals.}\label{fig:learning}\end{figure*}"]
    save("comparisons", learning+main)
    lines = [r"\clearpage\section{Forecasts, response and cost}",
             r"\begin{figure}[!htbp]\centering\includegraphics[width=\linewidth]{figures/diagnostics.pdf}",
             r"\caption{All panels use Test C. A gives the percentage reduction in rollout error from "
             r"pretraining. B shows the effect of incorrect coefficients in the pretrained arm. "
             r"Blue indicates positive values and dashes indicate missing values. C compares response "
             r"errors on each active axis. Points below the diagonal favor pretraining. The horizontal "
             r"line indicates zero predicted response. D plots forecast error against elapsed training "
             r"time, using circles for pretraining and squares for scratch. Colors in C and D denote "
             r"conditioning routes.}\label{fig:diagnostics}\end{figure}",
             r"\clearpage\section{Paired evaluations}"]
    lines += table(r"Test C mean error from scratch (S) and pretraining (P), percentage gain, and "
                   r"response errors by coefficient in S/P order. A dash indicates an undefined value.",
                   "matched", "llrrrl", r"Task & Route & S & P & Gain (\%) & Response S/P", rows)
    lines += [r"\clearpage"] + table(
        "Additional evaluations in scratch/pretrained order. The first two scores use Tests A and B. "
        "Terminal error, error increase after shifting coefficients and failure fraction use Test C.",
        "extra", "lllllll", "Task & Route & Test A & Test B & Terminal & Shift & Failure", extra)
    if cost:
        lines += [r"\clearpage"] + table(
            "Common-time validation on tasks with all eight runs. Entries give selected epoch, "
            "elapsed training seconds and validation error. The cap is in seconds.",
            "cost", "llrll", "Task & Route & Cap & Scratch & Pretrained", cost)
    if any(p["level"] == 3 for p in pairs):
        lines += [r"\clearpage\section{Rollout diagnostics}",
                  r"\begin{figure}[h]\centering\includegraphics[width=\linewidth]{figures/horizon.pdf}",
                  r"\caption{Stepwise error on Test C with three varying coefficients. Solid curves use "
                  r"pretraining and dashed curves start from scratch. Empty panels await evaluation.}\end{figure}"]
    field = report/"fields"/"advdiff-k3-fields-pretrained-s0.png"
    if field.stem in result["runs"] and field.exists():
        shutil.copyfile(field, FIGURES/"example.png")
        lines += [r"\begin{figure}[h]\centering\includegraphics[width=.79\linewidth]{figures/example.png}",
                  r"\caption{AD-3, fields method with pretraining, first Test C example. The solver "
                  r"and prediction use the same scale. The bottom row shows absolute error.}\end{figure}"]
    save("supplement", lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/phase1"))
    args = parser.parse_args()
    result = load(args.report/"results.json")
    TABLES.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    if result["planned"] != 72 or len(result["runs"]) != len(result["pairs"])*2:
        raise ValueError("Unexpected Phase I matrix")
    macros = reference(result, args.report.parent)
    macros.update(findings(result))
    # Bind the detailed interpretation to the reviewed run evidence. Other
    # machines and partial reruns get their own data-driven summaries above.
    digest = sha256((args.report/"results.json").read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    recorded = digest == "c99d672b1ecac0a81c3aac31d6c56c764b9382d0e178543134bac9038aa41d6c"
    if recorded:
        for key in ("abstractfinding","resultfinding","costfinding","discussionfinding","conclusionfinding"):
            macros[key] = ""
    lines = [r"\newcommand{\%s}{%s}" % (k, v) for k, v in macros.items()]
    if recorded:
        lines.append(r"\input{interpretation.tex}")
    save("findings", lines)
    tables(result, args.report)


if __name__ == "__main__":
    main()
