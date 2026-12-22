# Phase II · When Can PDE Foundation Models Serve as World Models?

[Experimental design](EXPERIMENT_DESIGN.md) · [Protocol](protocol.json) · [All 240 runs](reports/jobs.json)

Phase II compares pretrained and randomly initialized MORPH-Ti in 24 matched cases. Each case uses two or three varying coefficients, one PDE and one conditioning method. Full-data models are evaluated at epochs 1, 2, 4, 10 and 25. The data study uses 5%, 10%, 25%, 50% and 100% at epoch 25, sharing the full-data endpoint. All arms use a peak learning rate of `5e-5`. Each of the six tasks has 512 joint holdouts for one-step and rollout RMSE.

## Run or resume on Apple silicon

For a prepared Mac, use these commands from the repository root. The first command starts the queue in the background. To check an active queue, run just the second command.

```bash
phase-1/.venv/bin/python phase-2/src/run.py --device mps --detach
phase-1/.venv/bin/python phase-2/src/status.py
```

For a fresh installation, follow the [setup steps](#set-up-on-the-destination) below with the macOS build of PyTorch. Replace the CUDA check with `python -c 'import torch; assert torch.backends.mps.is_available()'` and use `python src/preflight.py --device mps`. Return to the repository root before using the commands above.

The queue verifies the dataset hashes and previously completed runs on each launch. Each worker resumes from the last saved epoch. If training finished before an interruption during evaluation, the worker reuses all saved weights and scores the scheduled checkpoints again. Logs live in `phase-2/runs/stdout.log` and `phase-2/runs/stderr.log`.

Detached mode uses `caffeinate -i` to prevent idle sleep during the queue. The MPS guard monitors macOS thermal pressure. It pauses at a batch boundary on serious, critical or unavailable readings and waits for 60 seconds of nominal or fair readings before continuing. The readings are recorded in `phase-2/runs/thermal.jsonl`.

## Optional transfer to a CUDA GPU

Keep both source directories together. Phase II imports the shared solvers, model and training utilities from `phase-1/src`. No Phase I training is needed. The small transfer archive contains the source, plan and design, and excludes arrays, third-party dependencies, model weights and local run state.

Use a fresh directory on the GPU host. Leave the Mac's `phase-2/runs/` on the Mac. The queue checks the device, code, data and PyTorch build on resume. Start all 240 runs on the same CUDA setup so that the comparisons use consistent hardware and precision. The steps below assume Linux with an NVIDIA GPU, a compatible driver, Git and Python 3.12.

To reuse the exact simulated arrays, also copy the following directories to the same relative paths before preparation. If they are absent, preparation regenerates the pools and holdouts from the fixed seeds. Different numerical libraries can produce small floating-point differences. Save a copy of the original `reports/design.json` to compare fingerprints.

- `phase-1/data/4x/vary2/` and `phase-1/data/4x/vary3/`
- `phase-2/data/vary2/` and `phase-2/data/vary3/`

## Set up on the destination

Start in the directory containing `phase-1/` and `phase-2/`. Install a CUDA-enabled build of the pinned PyTorch version compatible with the destination GPU. The check below must succeed before using the CUDA runner.

```bash
cd phase-1
python3.12 -m venv .venv
source .venv/bin/activate
git clone https://github.com/lanl/MORPH.git deps/MORPH
git -C deps/MORPH checkout --detach 667a5bd2e6504bcd18c8c7ee5c53be344ed3e996
python -m pip install -r requirements.txt
python -m pip install -e deps/MORPH
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.__version__, torch.cuda.get_device_name())'
python src/weights.py
cd ../phase-2
python -m pytest -q
cp -n reports/design.json reports/original-design.json
python -u src/prepare.py --workers 8
python src/preflight.py --device cuda
```

The weights script checks the official checkpoint digest. You can copy `phase-1/deps/morph-Ti-FM-max_ar1_ep225.pth` from the Mac before running it to avoid downloading the weights. The preflight trains briefly on training rows and checks checkpoint recovery. The macOS thermal guard only runs on MPS.

## Run on CUDA

From `phase-2/` in the activated environment, use a persistent terminal or cluster job. The runner uses one GPU. Run this command again on the same setup to resume after an interruption.

```bash
python -u src/run.py --device cuda
```

Use `python src/status.py` in a second terminal for progress. After the queue finishes, run `python src/verify.py` to check all checkpoints and generate `reports/paired.csv` and `reports/verification.json`. With `pdflatex` installed, run `mkdir -p paper` and `python src/appendix.py` to generate the rollout PDFs.
