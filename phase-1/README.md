# Phase I · Reproduction guide

[Project overview](../README.md) · [Experimental design](EXPERIMENT_DESIGN.md) · [Results](reports/phase1/README.md) · [Paper](paper/main.pdf) · [Build the paper](paper/README.md)

Phase I tests how pretrained MORPH-Ti responds to changed physical coefficients at a common initial state. A run trains one model for one equation and coefficient set. A pair holds the conditioning architecture and training recipe fixed and changes initialization.

| PDE | One varying | Two varying | Three varying |
|---|---|---|---|
| `advdiff` | $v_x$ | $v_x,v_y$ | $v_x,v_y,D$ |
| `wave` | $c_x$ | $c_x,c_y$ | $c_x,c_y,\gamma$ |
| `ch` | $a$ | $a,\kappa$ | $a,b,\kappa$ |

Every dataset crosses 32 training ICs with 32 physical vectors. The validation split has 128 trajectories. Each test has 512, covering new ICs, new parameters or both. The primary test holds out both. We measure 19-step rollout error and the error in high-minus-low responses. Four methods (`fields`, `controlnet`, `adaln`, `additive`) × two initializations (`scratch`, `pretrained`) × nine datasets give **72 runs**. Each uses 20 epochs, seed 0 and 304 updates per epoch.

**Recorded run.** All 36 pairs passed the audit. [View the paired outcomes](reports/phase1/README.md) and [verification totals](reports/phase1/verification.json). The Mac queue took 42.23 hours, including validation, evaluation and report generation. Training accounted for 37.33 GPU event hours. Throughput varied substantially during the sweep. The 28,735 thermal samples comprised 19,500 nominal and 9,235 fair readings. No thermal pause was triggered.

## Repository map

| Path | Contents |
|---|---|
| [`EXPERIMENT_DESIGN.md`](EXPERIMENT_DESIGN.md) | Equations, sampling, methods, budgets, metrics and analysis |
| [`config.json`](config.json) | Shared Phase I training settings |
| [`src/variation.py`](src/variation.py), [`data.py`](src/data.py), [`solver.py`](src/solver.py) | Split definitions, memory-mapped arrays and numerical solvers |
| [`src/prepare.py`](src/prepare.py), [`checks.py`](src/checks.py), [`verify_data.py`](src/verify_data.py) | Reproduction entry point and data acceptance |
| [`src/weights.py`](src/weights.py), [`model.py`](src/model.py) | Pinned upstream model and four conditioning methods |
| [`src/sweep.py`](src/sweep.py), [`training.py`](src/training.py), [`thermal.py`](src/thermal.py) | Queue, training, checkpointing and macOS thermal checks |
| [`src/evaluate.py`](src/evaluate.py), [`audit.py`](src/audit.py), [`report.py`](src/report.py) | Rollouts, evidence checks and portable outputs |
| [`tests/`](tests/) | Regression tests, including future-frame isolation and resume |
| [`reports/`](reports/) | Plan, solver and model checks, measurements and results |
| [`paper/`](paper/) | LaTeX, generated tables, figures and ICML draft |
| `data/`, `deps/`, `runs/` | Local generated arrays, upstream dependencies and run artifacts, excluded from Git |

## 1. Install

Run all commands after setup from `phase-1/`. Use Git, 64-bit Python 3.12 and the [pinned dependencies](requirements.txt). The reference hardware is an Apple M3 Ultra with PyTorch MPS. A CUDA build of the pinned PyTorch release can run the recipe on Linux or Windows. CPU is useful for verification. Backend and hardware differences can change numerical results. Allow 39.375 GiB for raw arrays and at least 80 GiB total free space for a full sweep. Each process trains one model.

### macOS or Linux

```bash
cd phase-1
python3.12 -m venv .venv
source .venv/bin/activate
```

### Windows PowerShell

```powershell
Set-Location phase-1
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### All platforms

```sh
git clone https://github.com/lanl/MORPH.git deps/MORPH
git -C deps/MORPH checkout --detach 667a5bd2e6504bcd18c8c7ee5c53be344ed3e996
python -m pip install -r requirements.txt
python -m pip install -e deps/MORPH
python -m pip check
python src/sweep.py --dry-run
```

The dry run prints the [job plan](reports/plan.json) without generating data or opening weights. The runner checks the editable checkout at the pinned commit. Keep its model source clean. The scripts use the upstream project and the foundation weights under their respective terms. Neither is redistributed here.

## 2. Prepare and verify

```sh
python src/prepare.py --workers 8
```

Preparation downloads and verifies the [Ti FM AR(1) weights](https://huggingface.co/mahindrautela/MORPH/blob/131d8069aa4b0756091b0168e46f07a605ed5514/models/FM/morph-Ti-FM-max_ar1_ep225.pth), runs numerical checks and tests, creates the nine datasets, checks all frame-zero fields, runs 24 CPU overfit and reload checks and calculates nine persistence baselines. It also checks the optimized Metal path when MPS is available. For offline use, place `morph-Ti-FM-max_ar1_ep225.pth` in `deps/` and add `--offline`. The file hash must match [the checkpoint record](reports/checkpoint.json). The model file is approximately 105 MiB.

To repeat individual checks or inspect one dataset, use the following commands. Generation verifies existing files in place. A changed plan or corrupt file fails verification.

```sh
python src/weights.py --offline
python src/checks.py
python src/variation.py --level 2 --pde ch --workers 8
python src/verify_data.py --workers 8
python -m pytest -q
python src/smoke.py --offline --device cpu
python src/evaluate.py --data data/4x/vary2 --output runs/persistence/vary2
```

The 2,688 trajectories for a given dataset live in `data/4x/vary{1,2,3}/{advdiff,wave,ch}/`. Open `manifest.json` for IC IDs, physical vectors, bank membership, normalization and file checksums. For example, use `numpy.load("data/4x/vary1/advdiff/train.npy", mmap_mode="r")`. The first 32 rows share the same initial field, with different horizontal velocities. Index as `[trajectory, time, channel, y, x]`.

## 3. Run the experiment

A single model and a matched pair can share a separate example directory. The pair will reuse the first model after auditing it.

```sh
python src/sweep.py --level 1 --pde advdiff --method fields --init scratch --offline --resume --output runs/example
python src/sweep.py --level 1 --pde advdiff --method fields --offline --resume --output runs/example
```

For the full matrix, choose **one** command. The detached Mac launcher starts the MPS queue, prevents idle system sleep during the job and writes `runs/phase1/stdout.log` and `stderr.log`. Keep the Mac powered and the user session active. The foreground commands work directly in an activated shell.

```sh
python src/launch_mac.py
```

```sh
python -u src/sweep.py --device mps --offline --resume --publish
```

```sh
python -u src/sweep.py --device cuda --offline --resume --publish
```

`--publish` rebuilds the report and manuscript on disk after completed pairs and at the end. It needs [TeX dependencies](paper/README.md) and prepared persistence results. Omit this option to train without TeX and run the report separately. No command posts to GitHub. To generate only a subset, pass `--level`, `--pde`, `--method` or `--init`. An optional `--freeze-base` diagnostic uses different run IDs and is excluded from Phase I reporting. Use a separate `--output` directory for alternatives. `--data` points to the parent of the `vary1` through `vary3` folders. `--checkpoint` selects an offline file with the same required SHA-256.

## 4. Monitor and resume

```sh
python src/status.py
```

The status shows the current run, saved epoch, validation error, failed jobs and thermal readings. For the detached Mac launcher, follow `tail -f runs/phase1/stdout.log` and inspect `runs/phase1/stderr.log`. `status.json` records job changes and `thermal.jsonl` contains timestamped macOS pressure readings during computation. A stale status file alone does not prove a process is alive.

The MPS path polls at batch or rollout boundaries at roughly five-second intervals. It pauses on serious, critical or unreadable pressure and resumes after 60 seconds continuously nominal or fair. [Apple's thermal state](https://developer.apple.com/library/archive/documentation/Performance/Conceptual/power_efficiency_guidelines_osx/RespondToThermalStateChanges.html) represents system pressure. No temperature in degrees is inferred. The detached launcher keeps the computer awake only for the job. It does not restart after reboot.

Rerun the same command after an interruption. A process lock rejects overlapping queues in the same output directory. Resume checks source, hardware, optimizer settings and data fingerprints. The last saved epoch restores model, optimizer, scheduler and RNG state. An unfinished epoch starts over. Each worker saves `best.pt`, `last.pt`, `history.json`, model and training metadata, `metrics.json`, `fields.png` and `summary.json`. A failed worker is recorded and retried once at the end with `--resume`. Persistent failures remain visible. A report build error does not stop further training.

## 5. Reproduce and interpret the tables

```sh
python src/report.py
python src/report.py --require-complete --paper
python src/verify_results.py
```

Use the first command for partial progress and the second for a complete release. The third independently recomputes aggregates from the stored trajectory and IC records, checks split identities and totals the thermal log. It requires a complete dataset of finite, nondivergent scores and raises an error for failures that need review. The strict command requires 72 audited runs, including histories, both checkpoints and the correct holdout and response counts. The report uses only the named Phase I jobs and matching datasets. It writes [paired CSV](reports/phase1/paired.csv), [cost CSV](reports/phase1/cost.csv), [persistence CSV](reports/phase1/persistence.csv), [evidence JSON](reports/phase1/results.json) and a [readable summary](reports/phase1/README.md).

For the primary scores, filter `paired.csv` to `split=test_both` and `metric=mean`. For coefficient effects select `metric=response.*` on `test_param` and `test_both`. Gains are percentages relative to scratch. A blank entry represents an undefined score. The cost table uses the smallest training time across all eight runs in each complete dataset. Interpret one-seed differences descriptively. See [the manuscript guide](paper/README.md) to rebuild from the distributed evidence without retraining.
