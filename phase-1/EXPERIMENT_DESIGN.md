# Phase I experimental design

[Reproduction commands](README.md) · [Training configuration](config.json) · [72 run IDs](reports/plan.json) · [Dataset fingerprints](reports/datasets.json) · [Results](reports/phase1/README.md)

## 1. Questions and units of comparison

We ask whether an autoregressive pretrained PDE model captures the effect of a prescribed change in a physical coefficient. The same state may evolve along many possible trajectories. State error measures forecast quality, while response error measures how well a model distinguishes those futures.

1. Does initializing MORPH-Ti from the foundation checkpoint improve a 19-step rollout?
2. Does it also improve the change between two trajectories that differ in exactly one coefficient?
3. Which conditioning mechanisms resolve that change on each PDE?
4. How do these outcomes vary as one, two or three coefficients are allowed to vary?
5. Do the answers differ for new initial conditions (ICs), new parameter vectors and combinations of both?

One comparison fixes the equation, active coefficients, method and seed. One model starts from random weights and one from the foundation checkpoint. Each run trains a separate network. No downstream weights pass between tasks. There are $3\times3\times4=36$ pairs and 72 runs. All use seed 0 and full fine-tuning. The seed count supports descriptive comparisons only.

## 2. Physical systems

All equations use the two-dimensional periodic domain $[0,2\pi)^2$. The grid has 128 distinct sites per axis with columns indexing $x$ and rows indexing $y$. Frame $n$ has time $n\Delta t$, for $n=0,\ldots,19$. Coefficients stay constant in space and time throughout a trajectory. Units are dimensionless.

### Advection–diffusion (AD, `advdiff`)

$$
u_t=-v_x u_x-v_y u_y + D\nabla^2u.
$$

Transport changes feature location. Diffusion attenuates fine spatial scales. The state is $u$. The exact Fourier solution multiplies each mode by $\exp[(-D|k|^2-i\,v\cdot k)t]$. The output interval is 0.05.

### Anisotropic damped wave (WAV, `wave`)

$$
u_{tt}+\gamma u_t=c_x^2u_{xx}+c_y^2u_{yy}.
$$

Two fields with the same displacement can have different velocities. The model receives and predicts both $u$ and $u_t$ as distinct scalar fields. Each Fourier mode evolves under the exact damped oscillator solution with squared frequency $c_x^2k_x^2+c_y^2k_y^2$. The output interval is 0.05.

### Cahn–Hilliard (CH, `ch`)

$$
u_t=\nabla^2(-au+bu^3-\kappa\nabla^2u).
$$

Mobility is one. The state is $u$. ETDRK4 advances the linear term in Fourier space and evaluates the cubic nonlinearity in real space. Keep only $|k_x|,|k_y|<128/4$ for the nonlinear term. Eight substeps yield each output interval of 0.015. All three [solvers](src/solver.py) compute in float64 and store float32 arrays.

## 3. Nested coefficient sets

| System | Physical vector in model order | Ranges in that order | Midpoints |
|---|---|---|---|
| AD | $(v_x,v_y,D)$ | $[-0.8,0.8],[-0.8,0.8],[0.008,0.040]$ | $(0,0,0.024)$ |
| WAV | $(c_x,c_y,\gamma)$ | $[0.6,1.4],[0.6,1.4],[0.1,1.2]$ | $(1,1,0.65)$ |
| CH | $(a,b,\kappa)$ | $[0.85,1.15],[0.8,1.2],[0.016,0.024]$ | $(1,1,0.020)$ |

| Dataset | Active coefficients | Held at midpoint | Runs |
|---|---|---|---:|
| AD-1 | $v_x$ | $v_y,D$ | 8 |
| AD-2 | $v_x,v_y$ | $D$ | 8 |
| AD-3 | $v_x,v_y,D$ | — | 8 |
| WAV-1 | $c_x$ | $c_y,\gamma$ | 8 |
| WAV-2 | $c_x,c_y$ | $\gamma$ | 8 |
| WAV-3 | $c_x,c_y,\gamma$ | — | 8 |
| CH-1 | $a$ | $b,\kappa$ | 8 |
| CH-2 | $a,\kappa$ | $b$ | 8 |
| CH-3 | $a,b,\kappa$ | — | 8 |

We begin with coefficients expected to give visible changes in transport, propagation or phase separation. Difficulty remains an empirical question. These are three nested subsets per equation. Changing level changes which coefficients vary, their combinations and the sampling density. A trend across levels cannot by itself establish a causal effect of dimensionality.

## 4. A crossed design for alternative futures

**For each training IC, simulate all 32 training parameter vectors.** Conversely, every vector appears with 32 training ICs. Within a PDE, the same IC ID gives bitwise identical stored frame zero at every level. For example, in AD-1, two corners transport the exact same field left and right with $v_x=\pm0.8$ while $v_y=0$ and $D=0.024$. A single prediction independent of $v_x$ cannot recover both futures.

### Initial conditions

For IC identifier $i$, draw a standard normal grid using NumPy `default_rng(2*i)`, keep Fourier modes with $2\leq |k|\leq7$, invert and scale to unit RMS. The missing zero mode enforces zero spatial mean. AD and WAV use this displacement directly. WAV uses seed $2i+1$ for an independent velocity with RMS 4. CH multiplies the field by 0.18. There are 56 IC identifiers per equation.

### Parameter banks

For $k$ active coordinates, hold all unused normalized coordinates at 0.5. In increasing model-axis order, fill active coordinates with the following rows. Convert each normalized coordinate $q$ into $\mu=\mu_{\min}+q(\mu_{\max}-\mu_{\min})$. Each Latin hypercube block uses an independent `scipy.stats.qmc.LatinHypercube(d=k, seed=seed).random(n)` call. Stratification is per block.

| Bank | First rows in lexicographic order | Following LHS block | Final LHS block | Size |
|---|---|---|---|---:|
| A | All $2^k$ vertices of $\{0,1\}^k$ | $16-2^k$ points, seed 1701 | 16, seed 1801 | 32 |
| B | None | 8, seed 1702 | 8, seed 1802 | 16 |
| C | All $2^k$ vertices of $\{0.25,0.75\}^k$ | $16-2^k$ points, seed 1703 | 16, seed 1803 | 32 |

The [design generator](src/variation.py) checks that all 80 physical vectors are distinct across banks for a given dataset. The vectors in C measure interpolation inside the declared ranges.

### Splits and sizes

| Purpose | Split key | Inclusive IC identifiers | Bank | Count |
|---|---|---|---|---:|
| Training | `train` | 0–15, 28–43 | A | 1,024 |
| Validation | `val` | 16–19, 44–47 | B | 128 |
| Test A, new IC | `test_ic` | 20–27, 48–55 | A | 512 |
| Test B, new parameters | `test_param` | 0–7, 28–35 | C | 512 |
| **Test C, joint holdout** | `test_both` | 20–27, 48–55 | C | 512 |

Each row is a full Cartesian product. Test letters name tasks. The bank column specifies their parameter vectors. The new ICs in Tests A and C are shared, as are the vectors in Tests B and C. Every (IC, physical vector) pair occurs in exactly one split within each dataset. We never split a trajectory into windows across sets. Each configuration contains 2,688 trajectories. The nine contain 9,216 training, 1,152 validation and 13,824 test trajectories, or 483,840 frames in total. Shared factors mean that these trajectories are statistically dependent.

Arrays have axes `[trajectory, time, channel, y, x]` and IC-major order. Manifests store the realized physical and normalized vectors, row IDs, times, solver metadata, train statistics and SHA-256 fingerprints. Standardize dynamic channels and each active coefficient with training-only means and population standard deviations. Set the mean of a constant coordinate to its fixed value and its scale to 1, so it encodes as exactly zero. Invert channel standardization for physical diagnostics.

## 5. Acceptance checks

- Verify analytic advection and wave modes including a constant mode against independent solutions, maximum absolute error at most $10^{-12}$.
- For IC 0 at all eight extreme three-dimensional corners, require mean drift below $10^{-10}$ for AD and CH. Allow increases at most $10^{-9}$ in AD L2 norm, wave energy and CH free energy. Compute derivatives spectrally.
- Compare CH with 8 and 16 internal steps per stored interval. Final relative L2 discrepancy must be below $10^{-4}$ at each extreme corner.
- Recompute split hashes, design identities, normalization and all initial fields. Check finite values and count response pairs on both C splits in all nine datasets.
- Verify the native checkpoint, zero-initialized conditioning paths, gradient routing and independent copy storage. Overfit a single full-resolution transition with dropout disabled, reload into a new model and replace future frames with NaNs. The 19 predictions must stay identical. These diagnostics never enter training results.

## 6. Model and initialization

We use the [pinned public MORPH implementation](https://github.com/lanl/MORPH/tree/667a5bd2e6504bcd18c8c7ee5c53be344ed3e996) with Ti width 256, patch size 8 and AR(1). The model maps a standardized state and three standardized coefficients to the next standardized state. We retain the native encoder, field fusion, transformer, positional encoding and decoder. Learned field identities give distinct roles to exchangeable scalar fields. Only dynamic slices enter the loss and feedback.

| Method | Where the parameters enter |
|---|---|
| `fields` | Broadcast all three coefficients as constant fields. Supply learned field identities before fusion. |
| `controlnet` | Copy the initialized transformer stack into independent storage. Add the encoded vector to the copy input and inject the copy output at each block through a separate zero-initialized projection. Train both branches. |
| `adaln` | At each pre-attention and pre-MLP normalization apply $(1+\gamma)\odot h+\beta$. Use a separate zero-initialized output projection at each site. |
| `additive` | Add a zero-initialized projection of the encoded vector once alongside positional information at the input to the block stack. |

The last three methods encode three coordinates through a 128-unit SiLU MLP to token width. Their zero projections preserve the unconditioned output initially. The fields method adds inputs directly. On MPS, depth-one inputs permit the center kernel plane of each zero-padded 3D convolution to be evaluated as a 2D convolution. The full parameter tensors remain in the checkpoints.

The scratch arm initializes native weights randomly. The pretrained arm strictly loads [the public Ti FM AR(1) file](https://huggingface.co/mahindrautela/MORPH/blob/131d8069aa4b0756091b0168e46f07a605ed5514/models/FM/morph-Ti-FM-max_ar1_ep225.pth) before conditioning. The filename contains `ep225` and serialized metadata records 231. Only model weights are imported. [Provenance](reports/checkpoint.json) includes the checksum and key audit. All 9,864,408 native parameters are trainable. Both arms use seed 10000 for newly introduced modules, identical minibatch order and fresh optimizers. Copies inherit their own arm's backbone. Low-rank adapters are inactive. The optional frozen control is excluded from Phase I.

## 7. Training and checkpoint selection

| Setting | Value |
|---|---|
| Supervision | Equal-weight mean squared error on standardized next-state channels |
| Epoch | All 1,024 × 19 adjacent transitions once, shuffled with seed $100000+\text{epoch}$ |
| Batch | 64 training, 32 evaluation |
| Budget | 304 updates per epoch × 20 epochs = 6,080 per run |
| AdamW | Betas (0.9, 0.999), epsilon $10^{-8}$, weight decay 0.01 excluding biases and LayerNorm |
| Peak learning rates | $10^{-4}$ native and copied blocks, $3\times10^{-4}$ new layers and embeddings |
| Schedule | Linear warmup through update 304, cosine decay to 10% of peak at update 6,080 |
| Gradient norm | Global clipping at 1 |
| Compute | Apple M3 Ultra via MPS, BF16 autocast, FP32 loss and at least FP32 reductions |
| Selection | Earliest minimum finite 19-step error over 128 validation trajectories, evaluated every epoch |

Complete all 20 epochs. Record best and last weights with optimizer, scheduler, RNG, resolved configuration, code and data fingerprints. Resume at epoch boundaries. A full sweep entails 1,440 epochs, 437,760 optimizer updates and 28,016,640 training transition presentations. Test scores never select a checkpoint or alter the schedule.

## 8. Evaluation and controls

Feed frame zero and the prescribed vector into the model. Reinsert that same vector at each step and recursively feed predictions for all 19 future steps. Each rollout starts independently. The primary outcome is Test C mean relative spatial L2 error in physical units,

$$
E=\frac{1}{19NC}\sum_{i=1}^N\sum_{t=1}^{19}\sum_{c=1}^C
\frac{\|\hat u_{itc}-u_{itc}\|_2}{\max(\|u_{itc}\|_2,10^{-8})}.
$$

Record every time and channel, terminal error and trajectory means. Any channel error above 10 at any step flags divergence. Nonfinite trajectories are flagged separately. Retain failures and write undefined scores as JSON null. No clipping or filtering.

### Response at a common initial state

For each active axis $j$ on Tests B and C, pair settings at normalized coordinates 0.25 and 0.75 with every other coordinate and the complete IC held fixed. Subtract low from high for the true and predicted states independently. Divide each channel difference by its training standard deviation before pooling squared norms over matched pairs, future times, channels and space.

$$
R_j=\sqrt{\frac{\sum\|\Delta_j\hat u-\Delta_j u\|_2^2}{\sum\|\Delta_j u\|_2^2}}.
$$

Each active axis has $16\times2^{k-1}$ pairs per split, giving 16, 32 or 64. Each method contributes 18 joint-holdout axis comparisons across the nine datasets. An exact response gives 0. Predicting no difference gives 1 for a nonzero signal. Record denominators and flag standardized signal RMS below $10^{-8}$. A zero denominator makes the ratio undefined.

### Controls and diagnostics

- **Persistence** repeats frame zero. A deterministic cyclic shift of parameter IDs within each IC measures the change in forecast error under incorrect conditioning. Reusing those rollouts is valid because frame zero is identical.
- **Physical fidelity** measures mean drift for AD and CH, dissipation of AD L2, wave energy $\langle v^2+c_x^2u_x^2+c_y^2u_y^2\rangle/2$ and CH energy $\langle -au^2/2+bu^4/4+\kappa|\nabla u|^2/2\rangle$. Report deviations from solver diagnostics and increases between frames.
- **Transfer** reports both values, scratch minus pretrained, and $100(E_s-E_p)/E_s$ for nonzero scratch error. Negative gain means negative transfer. Analyze state and response gains separately.
- **Cost** records training time, GPU events, transitions per second, parameter counts, sampled MPS allocation and estimated FLOPs. The estimate approximates training as three forward passes and covers dense, attention and convolution arithmetic. Memory samples are lower bounds. Once all eight runs for a dataset finish, use the shortest total measured training time as a shared cap and compare the best validation errors attained by then. This analysis is separate from full-budget tests and excludes foundation pretraining.

## 9. Execution and interpretation

One worker runs at a time. On macOS, the MPS queue checks [system thermal pressure](https://developer.apple.com/library/archive/documentation/Performance/Conceptual/power_efficiency_guidelines_osx/RespondToThermalStateChanges.html) approximately every five seconds at computation boundaries. Serious, critical or unavailable readings pause further batches. Nominal or fair readings must persist for 60 seconds to resume. These are pressure states, not chip temperatures. The queue retries failed jobs once after the first pass when resume is enabled. Reports must disclose incomplete runs.

The manuscript draws on this Phase I matrix and newly computed diagnostics. We reserve claims about extrapolation, interventions within a trajectory, frozen-feature reuse and variability across seeds for separate studies. Equal update budgets do not equalize architecture costs. Neither a small state error nor a response score below one alone establishes full physical fidelity.
