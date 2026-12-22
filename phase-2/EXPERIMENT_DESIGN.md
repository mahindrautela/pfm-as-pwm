# When Can PDE Foundation Models Serve as World Models?

**Phase II · Approved experimental design**

We compare full fine-tuning of MORPH-Ti with training the identical architecture from scratch. We ask when pretraining reduces one-step and free-running prediction error as we vary the number of training epochs or the amount of training data. A world model here predicts a state sequence under prescribed physical coefficients that remain constant during the sequence. This protocol covers fixed-parameter forecasting. A change of parameters within an ongoing trajectory is outside its scope.

[Machine-readable design](protocol.json) · [Phase I model and solver specifications](../phase-1/EXPERIMENT_DESIGN.md)

## Matched cases

Phase II covers **24 matched cases** across three PDEs, two coefficient sets per PDE and four conditioning methods. Each case compares scratch and pretrained initializations. We retain Phase I case IDs 13–36 so that the same ID always refers to the same task and method.

| Equation | Two varying coefficients | Three varying coefficients |
|---|---|---|
| Advection–diffusion | 13–16 · $v_x,v_y$ | 25–28 · $v_x,v_y,D$ |
| Anisotropic damped wave | 17–20 · $c_x,c_y$ | 29–32 · $c_x,c_y,\gamma$ |
| Cahn–Hilliard | 21–24 · $a,\kappa$ | 33–36 · $a,b,\kappa$ |

Within each cell the methods, in order, are parameter fields, a trainable ControlNet-style copy, adaptive LayerNorm and an additive token embedding. The [physical systems and model definitions](../phase-1/EXPERIMENT_DESIGN.md) specify the grids, time intervals, parameter ranges, initial states and architectures. Keep the 1,024-trajectory training pool per task. Reset the optimizer, scheduler and model for every independent run. Match order, newly added weights, batch size and random seed 0 across each pair. A single seed supports descriptive comparisons.

For example, case 31 is the three-coefficient wave task with adaptive LayerNorm. For each initialization, train five models, one at each data fraction. Score the full-data model at epochs 1, 2, 4, 10 and 25 and the four smaller-data models only at epoch 25. Every case follows this pattern.

## Two studies and one shared reference

The common reference uses 100% data and 25 epochs. The existing Phase I runs end at epoch 20 and store just the best and last checkpoints. Their relative L2 summaries cannot recover the required RMSE curves. Train the reference from the original two initializations under a 25-epoch schedule.

**Every model uses a peak learning rate of $5\times10^{-5}$ for all trainable weights.** This includes the native backbone, any copied blocks, field identities, embeddings and conditioning projections. Both initializations use AdamW with 5% linear warmup rounded to an integer number of updates, followed by cosine decay to $5\times10^{-6}$. Apply weight decay of 0.01 except on biases and LayerNorm parameters, and clip the global gradient norm at 1.

| Study | Variable | Fixed setting | Additional runs |
|---|---|---|---:|
| Training budget | Evaluate at epochs 1, 2, 4, 10 and 25 | 100% training data | 48 |
| Data budget | 5%, 10%, 25%, 50%, 100% of training trajectories | 25 epochs | 192 |
| **Total** | **Five training conditions per arm** | **9 evaluation points per arm** | **240** |

The epoch-25 full-data checkpoint supplies the 100% data point in both studies. The training-budget study contributes 120 matched evaluations. The four smaller data fractions add 96, giving 216 distinct paired evaluations and 432 model checkpoints to score.

### 1. Training budget

Train each full-data arm once through epoch 25 under one fixed schedule. Save and score the weights on the locked test set **only at epochs 1, 2, 4, 10 and 25**. Report both RMSEs at each of these five points, even if performance worsens. Intermediate recovery checkpoints serve only to resume interrupted training. For the data-budget study, use the weights at exactly epoch 25.

At full data, each epoch contains 19,456 transitions and 304 updates of batch size 64. The final reference checkpoint has received 7,600 updates. Matching epochs here equalizes training examples and optimizer steps within each pair. Architecture costs and wall times can differ.

| Epoch | 1 | 2 | 4 | 10 | 25 |
|---|---:|---:|---:|---:|---:|
| Cumulative optimizer updates | 304 | 608 | 1,216 | 3,040 | 7,600 |

### 2. Data budget

Use nested subsets of complete trajectories. Keep every time step of a selected trajectory. The 25-epoch rule gives fewer optimizer updates for a smaller dataset, so this measures the effect of reducing data under a fixed number of passes.

| Requested fraction | Trajectories | Actual fraction | Updates per epoch | Updates in 25 epochs |
|---|---:|---:|---:|---:|
| 5% | 51 | 4.98% | 16 | 400 |
| 10% | 102 | 9.96% | 31 | 775 |
| 25% | 256 | 25% | 76 | 1,900 |
| 50% | 512 | 50% | 152 | 3,800 |
| 100% | 1,024 | 100% | 304 | 7,600 |

Use three successive permutations of 32 indices from NumPy default_rng seeded with 20261221, for the ICs, parameter IDs and offsets. For each offset $d$ in its permuted order and each position $t=0,\ldots,31$, pair IC $I_t$ with parameter $P_{(t+d)\bmod 32}$. Take prefixes of this ordering. It visits every combination exactly once. The 51-trajectory prefix contains 19 ICs with two futures and 13 with one. At 25% every IC has eight futures. Reuse the index plan across methods, arms and levels. Fit normalization on the selected training subset only. Include the short final batch at 5% and 10%.

## Held-out evaluation

The new test set crosses 16 new ICs (IDs 56–71) with 32 new in-range parameter vectors per task, giving 512 trajectories. For level $k\in\{2,3\}$, use a SciPy Latin hypercube in $k$ active dimensions with seed $20261221+k$. Map its columns in increasing physical slot order. Set inactive normalized coordinates to 0.5. The planned IC IDs and physical vectors are disjoint from the training, validation and previously examined holdouts. Share the exact IC arrays across parameter settings and complexity levels. Each dataset has one test manifest shared by every method, arm and budget. The six new holdouts require 3,072 simulations and 5 GiB of raw float32 states.

Freeze the manifest, example IDs, training schedules and reporting rules before fitting. Keep all test labels out of model selection, normalization and optimization. The existing 128 validation trajectories per task may support operational checks. They never determine the reported checkpoint. Evaluate the prespecified test comparisons without adapting subsequent training to the test curves. Withhold comparative results until training settings are locked for all runs.

Only two scientific outcomes enter the paper. Evaluate all 19 target frames, in physical units after reversing training normalization.

1. **One-step RMSE.** For target frame $t$, predict from the true solver state $x_{t-1}$ and the prescribed vector. Repeat independently for $t=1,\ldots,19$.
2. **Rollout RMSE.** Start at true frame 0. For every subsequent step, feed back the model's previous prediction with the same vector. The first step is identical to the corresponding one-step forecast.

For each state channel $c$ and prediction protocol $m$, use

$$
\mathrm{RMSE}_{m,c} =
\sqrt{\frac{1}{19N H W}
\sum_{i=1}^{N}\sum_{t=1}^{19}\sum_{y,x}
(\hat u^{m}_{i,t,c,y,x}-u_{i,t,c,y,x})^2}.
$$

Here $N=512$ and $H=W=128$. Pool squared errors before taking the square root. Report displacement and velocity separately for waves so their different units and magnitudes remain interpretable. Make comparisons within each physical task. Do not pool raw RMSE across equations. Keep failures visible and mark undefined outcomes.

## Paper and appendix

Use one section per study. For each physical channel, show one-step and rollout RMSE side by side, with scratch and pretrained predictions evaluated on identical trajectories. Use epoch on the horizontal axis for the training-budget study and training percentage for the data-budget study. Give all 24 case IDs and both arms' measured RMSEs in the accompanying tables. A lower RMSE favors that arm on that particular task, budget and channel. Present the two wave channels separately when their rankings disagree. Do not combine them into a single ranking using an arbitrary scale. Keep relative L2, response scores, parameter shuffling and physical diagnostics out of this paper's outcome tables.

### Rollout appendix

Use the same prespecified joint-holdout example (IC 56, parameter ID 0) for every condition of a task. For each case show the initial state and alternating future steps 1, 3, 5, …, 19. Align three rows for solver ground truth, scratch and pretrained predictions, using one shared color range per channel and example across budgets. Include both wave channels. Index the plots by equation, level, method and budget. Render the five selected full-data checkpoints and the four smaller data fractions at epoch 25. Link both studies to the same full-data endpoint figure. Across 24 cases this yields 216 distinct paired comparisons and 288 channel-specific panels. Use a separate searchable appendix so the main paper remains readable.

## Reproducibility

Store realized training subsets, test IDs and checksums, seeds, source revision, optimizer settings, epoch weights and sufficient sums to reproduce each RMSE. Store the selected example fields for plotting. Stream other predictions into float64 sums of squares. Keep Phase I evidence separate. On the Mac Studio, use a serial resumable MPS queue and the same thermal guard as Phase I. Keep hardware logs separate from the two scientific outcomes.

The plan contains 6,000 training epochs and 694,800 optimizer updates. Those totals exclude inference. The test protocol requires 8,404,992 one-step and rollout predictions combined before sharing the identical first prediction. Wall time depends on throughput and thermal pressure.
