"""Searchable rollouts for the fixed example, with matched scales across all budgets."""
import argparse
import shutil
import subprocess
import matplotlib as mpl
import numpy as np
from PIL import Image

from plan import HOME, REPORTS, RUNS, PROTOCOL, PDE, METHOD, cases, jobs, load, digest

FRAMES = PROTOCOL["appendix"]["frames"]
POINTS = [(100,e) for e in (1,2,4,10,25)]+[(p,25) for p in (5,10,25,50)]
NAMES = {"advdiff":"Advection--diffusion", "wave":"Damped wave", "ch":"Cahn--Hilliard"}
PALETTE = (mpl.colormaps["RdBu_r"](np.linspace(0,1,127))[:,:3]*255).round().astype("u1")
PALETTE = np.vstack((PALETTE,np.array([[255]*3],dtype="u1")))

PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[paperwidth=14in,paperheight=12.5in,margin=.52in]{geometry}
\usepackage{graphicx,xcolor,helvet}
\usepackage[bookmarksopen=true,bookmarksdepth=2,hidelinks]{hyperref}
\renewcommand{\familydefault}{\sfdefault}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\definecolor{ink}{HTML}{163650}
\definecolor{accent}{HTML}{007565}
\newcommand{\striprow}[2]{\noindent\makebox[1.36in][l]{\bfseries #1}%
\raisebox{-.45\height}{\includegraphics[width=11.55in,height=1in]{#2}}\par}
\begin{document}
\color{ink}
"""


def save_image(indices,path):
    image=Image.fromarray(indices.astype("u1"))
    image.putpalette(PALETTE.ravel().tolist())
    image.save(path,optimize=True,bits=8)


def strip(x,limit,path):
    images=np.full((128,132*len(FRAMES)),127,dtype="u1")
    for t,frame in enumerate(FRAMES):
        values=x[frame,::-1,:].astype(float)/limit
        if abs(values).max()>1.000001:
            raise ValueError("Shared scale would clip a field")
        images[:,132*t+2:132*t+130]=np.rint(63*(values+1)).astype("u1")
    save_image(images,path)


def arrays(case):
    pairs={}
    reference=None
    for job in jobs():
        if job["case"]!=case:
            continue
        root=RUNS/job["id"]
        for epoch in job["score_epochs"]:
            path=root/f"epoch-{epoch:02}.npz"
            if digest(path)!=load(path.with_suffix(".json"))["arrays_sha256"]:
                raise ValueError("Array changed since scoring")
            with np.load(path) as f:
                if reference is None:
                    reference=f["ground_truth"]
                if not np.array_equal(f["ground_truth"],reference):
                    raise ValueError("Inconsistent example across arms or budgets")
                pairs.setdefault((job["percent"],epoch),{})[job["init"]]=f["rollout"]
    if set(pairs)!=set(POINTS):
        raise ValueError("Missing appendix evaluation")
    return reference,pairs


def section(case,eq,level,route,folder,design):
    ref,pairs=arrays(case)
    names=design["tasks"][f"{eq}-{level}"]["channels"]
    mu=design["tasks"][f"{eq}-{level}"]["test_vectors"]["mu"][0]
    formula={"advdiff":r"v_x,v_y,D","wave":r"c_x,c_y,\gamma","ch":r"a,b,\kappa"}[eq]
    coeffs=r"$("+formula+r")=("+",".join(f"{v:.5g}" for v in mu)+r")$"
    for c,channel in enumerate(names):
        limit=max(np.max(np.abs(x[FRAMES,c])) for x in
                  [ref]+[pred for arms in pairs.values() for pred in arms.values()])
        prefix=f"c{case}-{channel}"
        truth=prefix+"-truth.png"
        strip(ref[:,c],limit,folder/truth)
        title=f"Case {case}   /   {PDE[eq]}-{level}   /   {METHOD[route]}   /   "+(
              "Velocity" if c else ("Displacement" if eq=="wave" else "State"))
        for page in range(3):
            first=page*3
            yield r"\clearpage"
            bookmark=title+" - "+["Epochs 1, 2, 4","Epochs 10, 25 and 5 percent","10, 25, 50 percent"][page]
            yield r"\pdfbookmark[1]{"+bookmark+r"}{"+f"{prefix}-{page}"+"}"
            yield r"{\LARGE\bfseries "+title+r"}\hfill {\large "+NAMES[eq]+r" \quad \thepage}\par\medskip"
            yield (r"IC 56 \quad Test vector 0 \quad "+coeffs+r"\hfill $"+f"{-limit:.3f}$ "+
                   r"\includegraphics[width=1.8in,height=.10in]{scale.png} $"+f"{limit:.3f}"+r"$\par")
            yield r"\medskip\makebox[1.36in][l]{Forecast step}%"
            yield "".join(r"\makebox[1.05in]{\bfseries "+str(f)+"}" for f in FRAMES)+r"\par"
            for pct,e in POINTS[first:first+3]:
                tag=f"{prefix}-d{pct}-e{e}"
                subtitle=("Full-data training" if pct==100 else "Reduced-data training")
                if pct==100 and e==25:
                    subtitle="Full-data reference for both studies"
                yield (r"\vspace{.13in}{\large\color{accent}\bfseries "+subtitle+
                       r" \quad "+str(pct)+r"\% data \quad Epoch "+str(e)+r"}\par\smallskip")
                yield r"\begingroup\offinterlineskip"
                yield r"\striprow{Ground truth}{"+truth+"}"
                for arm,label in (("scratch","Scratch"),("pretrained","Pretrained")):
                    file=f"{tag}-{arm}.png"
                    strip(pairs[pct,e][arm][:,c],limit,folder/file)
                    yield r"\vskip 2pt\striprow{"+label+"}{"+file+"}"
                yield r"\endgroup"
            yield (r"\vfill\small Phase II \quad Free-running predictions from the same initial state."
                   r"\hfill All panels for this case and channel share a symmetric physical scale.")


def build(eq):
    folder=RUNS/"appendix"/eq
    folder.mkdir(parents=True,exist_ok=True)
    save_image(np.tile(np.arange(127),(8,1)),folder/"scale.png")
    design=load(REPORTS/"design.json")
    tex=[PREAMBLE]
    for case,(level,pde,method) in cases().items():
        if eq==pde:
            tex.extend(section(case,eq,level,method,folder,design))
    tex.append(r"\end{document}")
    (folder/"index.tex").write_text("\n".join(tex)+"\n")
    for _ in range(2):
        subprocess.run(["pdflatex","-halt-on-error","-interaction=nonstopmode","index.tex"],
                       cwd=folder,stdout=subprocess.DEVNULL,check=True)
    log=(folder/"index.log").read_text(errors="replace")
    expected=48 if eq=="wave" else 24
    if f"({expected} pages" not in log or "Overfull" in log:
        raise ValueError(f"Check appendix pagination at {folder}")
    output=HOME/"paper"/f"rollouts-{eq}.pdf"
    shutil.copyfile(folder/"index.pdf",output)
    print(output,expected,"pages",output.stat().st_size,"bytes")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pde",choices=tuple(PDE))
    args=p.parse_args()
    for eq in [args.pde] if args.pde else PDE:
        build(eq)
