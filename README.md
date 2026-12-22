# Can a pretrained PDE model predict the effect of a parameter change?

**Phase II** · [When Can PDE Foundation Models Serve as World Models?](phase-2/EXPERIMENT_DESIGN.md) The next study covers 24 matched cases with two or three varying coefficients. We will compare full-data models at epochs **1, 2, 4, 10 and 25** and data fractions at epoch 25. All models use the same peak learning rate of $5\times10^{-5}$. The results below cover Phase I.

Start two waves from identical displacement and velocity fields. Increase the damping in just one simulation. A model can predict plausible waves in both cases and still miss the difference in amplitude. **Phase I** measures both forecast accuracy and the accuracy of the predicted change using [LANL MORPH-Ti](https://github.com/lanl/MORPH/tree/667a5bd2e6504bcd18c8c7ee5c53be344ed3e996).

[Full experiment design](phase-1/EXPERIMENT_DESIGN.md) · [Reproduction guide](phase-1/README.md) · [Paired results](phase-1/reports/phase1/README.md) · [Manuscript](phase-1/paper/main.pdf)

## Phase I findings

**All 72 runs finished.** Under a shared 20-epoch schedule, the randomly initialized models had lower joint-holdout rollout error in all 36 matched pairs. Median error across models was **0.292 from scratch** and **0.446 with pretraining**. The median of the 36 paired relative increases was **56.5%**. These are descriptive results for seed 0.

| Test C measure | Scratch | Pretrained |
|---|---:|---:|
| Lower mean rollout error within a pair | 36/36 | 0/36 |
| Lower coefficient-response error within a pair | 69/72 | 3/72 |
| Responses better than predicting no change | 72/72 | 68/72 |
| Lowest rollout error across the four routes, by number of tasks | AdaLN on 6/9 | Fields on 5/9 |

The three exceptions for response were wave damping with parameter fields and the interfacial coefficient in the two- and three-parameter Cahn–Hilliard tasks with a control copy. This distinction matters when the objective is to predict the effect of changing a coefficient.

![Training loss, validation error and number of comparisons favoring pretraining by epoch](phase-1/paper/figures/learning.png)

Pretraining led on validation rollout error in 30 of 36 pairs after one epoch and in one pair after 20 epochs. The shaded bands show the middle half of the models. These curves track training and validation. Test results use the earliest minimum validation error for each model.

[Paired CSV](phase-1/reports/phase1/paired.csv) · [Independent reduction checks](phase-1/reports/phase1/verification.json) · [Analysis data](phase-1/reports/phase1/results.json)

## Same initial state, different futures

![One initial wave field evolved with two damping coefficients, and their difference](phase-1/reports/wave_response.png)

The example uses a held-out wave initial state. The solver evolves it twice with the same wave speeds. The difference starts at zero and grows as the two waves dissipate energy at different rates.

## Phase I design

Each row gives three separate datasets. Every level adds one varying coefficient. The remaining coefficients stay at their physical midpoints. A parameter vector stays fixed throughout each simulation.

| Equation | One varying | Two varying | Three varying |
|---|---|---|---|
| Advection–diffusion | $v_x$ | $v_x,v_y$ | $v_x,v_y,D$ |
| Anisotropic damped wave | $c_x$ | $c_x,c_y$ | $c_x,c_y,\gamma$ |
| Cahn–Hilliard | $a$ | $a,\kappa$ | $a,b,\kappa$ |

For each dataset, **32 initial states × 32 parameter vectors** produce 1,024 training trajectories. Each initial state occurs with every parameter vector. Each trajectory contains 20 frames on a periodic $128\times128$ grid. We reuse initial states across levels and keep whole trajectories together.

| Split | Initial states | Parameter vectors | Trajectories per dataset |
|---|---|---|---:|
| Training | 32 | 32 | 1,024 |
| Validation | 8 new | 16 new | 128 |
| Test A | 16 new | 32 training | 512 |
| Test B | 16 training | 32 new | 512 |
| **Test C, primary** | **16 new** | **32 new** | **512** |

The nine datasets contain 24,192 trajectories in total. Four methods condition MORPH-Ti using constant fields, a trainable ControlNet-style branch, adaptive LayerNorm or an additive token embedding. Each method starts once from the official checkpoint and once from random weights. The **72 runs** use seed 0, 20 epochs, 6,080 optimizer updates per model and the same within-pair training order. [View every run ID](phase-1/reports/plan.json).

Starting at the true frame zero, each model feeds its predictions back for 19 steps. We compare physical-space relative L2 errors and high-minus-low responses on matched pairs. A response score of 1 equals the error from predicting no change. Gains above zero favor pretraining. This single-seed study measures interpolation and full fine-tuning under one training recipe.

## Reproduce Phase I

Start at the repository root with Git and Python 3.12. Allow about 40 GiB for state arrays plus space for the dependency checkout, weights, optimizer states and both checkpoints per run. Reserve at least 80 GiB in total. Use TeX Live with `latexmk` and BibTeX to regenerate the PDF.

```bash
cd phase-1
python3.12 -m venv .venv
source .venv/bin/activate
git clone https://github.com/lanl/MORPH.git deps/MORPH
git -C deps/MORPH checkout --detach 667a5bd2e6504bcd18c8c7ee5c53be344ed3e996
python -m pip install -r requirements.txt
python -m pip install -e deps/MORPH
python src/sweep.py --dry-run
python src/prepare.py --workers 8
python -u src/sweep.py --device mps --offline --resume --publish
```

`prepare.py` verifies the foundation weights, tests the solver and model, generates or verifies the nine datasets and scores persistence. The sweep checks each saved run before reuse. The `--publish` option rebuilds the **local** report and PDF after each pair and at completion. Nothing is uploaded. For a detached run on macOS, use `python src/launch_mac.py` in place of the last command. See the [Phase I guide](phase-1/README.md) for Windows, Linux, a single pair, offline weights, monitoring and independent report generation.

All Phase I code, tests, evidence and manuscript sources live in [`phase-1/`](phase-1/). Large arrays, third-party checkouts, checkpoints and machine logs are excluded from Git. The report identifies missing pairs and includes only verified Phase I comparisons.
