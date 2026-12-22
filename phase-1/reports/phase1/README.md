# Phase I results

**72/72 audited runs · 36/36 matched pairs**

Complete matrix.

[Design](../../EXPERIMENT_DESIGN.md) · [Paired errors and gains](paired.csv) · [Equal-time validation](cost.csv) · [Full evidence and pending IDs](results.json)

## Joint holdout

Each estimate averages 512 trajectories, 19 future steps and all state channels. Positive gain favors pretraining. Response columns show scratch → pretrained. A response error of 1 matches a predictor insensitive to the chosen coefficient. All comparisons use one training seed.

- For forecast error, scratch was lower in **36** and pretraining was lower in **0** of 36 defined comparisons.
- For coefficient-response error, scratch was lower in **69** and pretraining was lower in **3** of 72 defined comparisons.

AD denotes advection–diffusion, WAV the damped wave and CH Cahn–Hilliard. The number gives the count of varying coefficients.

| Dataset | Method | Scratch | Pretrained | Gain (%) | Response by axis |
|---|---|---:|---:|---:|---|
| AD-1 | fields | 0.2800 | 0.4385 | -56.6153 | vx 0.3615 → 0.4592 |
| AD-1 | controlnet | 0.3057 | 0.4580 | -49.8386 | vx 0.3340 → 0.4769 |
| AD-1 | adaln | 0.2387 | 0.4764 | -99.5686 | vx 0.2492 → 0.4844 |
| AD-1 | additive | 0.2299 | 0.4770 | -107.4865 | vx 0.2658 → 0.4707 |
| WAV-1 | fields | 0.2829 | 0.3696 | -30.6310 | cx 0.4318 → 0.5431 |
| WAV-1 | controlnet | 0.3609 | 0.3919 | -8.5916 | cx 0.5006 → 0.5208 |
| WAV-1 | adaln | 0.2093 | 0.4235 | -102.3677 | cx 0.3228 → 0.6434 |
| WAV-1 | additive | 0.2294 | 0.4082 | -77.9854 | cx 0.3822 → 0.5981 |
| CH-1 | fields | 0.3536 | 0.4374 | -23.6804 | a 0.6291 → 1.0614 |
| CH-1 | controlnet | 0.2867 | 0.4285 | -49.4765 | a 0.5834 → 0.6375 |
| CH-1 | adaln | 0.2992 | 0.4677 | -56.3271 | a 0.5900 → 0.7491 |
| CH-1 | additive | 0.3571 | 0.4526 | -26.7424 | a 0.6419 → 0.7881 |
| AD-2 | fields | 0.3158 | 0.4709 | -49.1123 | vx 0.3959 → 0.4921, vy 0.3874 → 0.5001 |
| AD-2 | controlnet | 0.2677 | 0.5120 | -91.2550 | vx 0.3185 → 0.5119, vy 0.3161 → 0.5280 |
| AD-2 | adaln | 0.2643 | 0.5059 | -91.4009 | vx 0.2726 → 0.5189, vy 0.2799 → 0.5120 |
| AD-2 | additive | 0.2925 | 0.4991 | -70.6192 | vx 0.3190 → 0.4885, vy 0.3200 → 0.4908 |
| WAV-2 | fields | 0.3259 | 0.3663 | -12.3978 | cx 0.4779 → 0.5256, cy 0.4743 → 0.5129 |
| WAV-2 | controlnet | 0.3394 | 0.3899 | -14.8818 | cx 0.4843 → 0.5235, cy 0.4849 → 0.5325 |
| WAV-2 | adaln | 0.2091 | 0.4231 | -102.3093 | cx 0.3178 → 0.6361, cy 0.3197 → 0.5488 |
| WAV-2 | additive | 0.2514 | 0.4122 | -63.9810 | cx 0.4117 → 0.6028, cy 0.4175 → 0.5540 |
| CH-2 | fields | 0.3594 | 0.4374 | -21.6799 | a 0.6438 → 0.9051, kappa 0.7920 → 1.0788 |
| CH-2 | controlnet | 0.3023 | 0.4241 | -40.2800 | a 0.5743 → 0.6664, kappa 0.7805 → 0.7534 |
| CH-2 | adaln | 0.2881 | 0.4715 | -63.6211 | a 0.5583 → 0.7558, kappa 0.7152 → 0.9092 |
| CH-2 | additive | 0.3583 | 0.4551 | -26.9904 | a 0.6366 → 0.7551, kappa 0.7942 → 0.8312 |
| AD-3 | fields | 0.3059 | 0.4897 | -60.1077 | vx 0.3752 → 0.4964, vy 0.3673 → 0.5178, D 0.6226 → 0.8098 |
| AD-3 | controlnet | 0.2679 | 0.5007 | -86.8802 | vx 0.3141 → 0.5049, vy 0.3076 → 0.5124, D 0.5455 → 0.5847 |
| AD-3 | adaln | 0.2504 | 0.4990 | -99.2661 | vx 0.2635 → 0.4971, vy 0.2722 → 0.4944, D 0.4731 → 0.5032 |
| AD-3 | additive | 0.2811 | 0.4838 | -72.1192 | vx 0.3121 → 0.4688, vy 0.3147 → 0.4875, D 0.5303 → 0.5318 |
| WAV-3 | fields | 0.3218 | 0.3496 | -8.6333 | cx 0.4764 → 0.4938, cy 0.4804 → 0.4805, gamma 0.6343 → 0.5865 |
| WAV-3 | controlnet | 0.3430 | 0.3835 | -11.8104 | cx 0.4935 → 0.5160, cy 0.4893 → 0.5160, gamma 0.4774 → 0.5828 |
| WAV-3 | adaln | 0.1971 | 0.4125 | -109.3125 | cx 0.3082 → 0.6137, cy 0.3068 → 0.5336, gamma 0.3552 → 0.6259 |
| WAV-3 | additive | 0.2473 | 0.4025 | -62.7988 | cx 0.4052 → 0.5914, cy 0.4079 → 0.5466, gamma 0.4841 → 0.6201 |
| CH-3 | fields | 0.3610 | 0.4597 | -27.3532 | a 0.6383 → 0.9326, b 0.8011 → 2.0897, kappa 0.7856 → 1.0553 |
| CH-3 | controlnet | 0.2917 | 0.4334 | -48.6051 | a 0.5784 → 0.6684, b 0.6759 → 0.7948, kappa 0.7955 → 0.7501 |
| CH-3 | adaln | 0.2978 | 0.4710 | -58.1685 | a 0.5479 → 0.7619, b 0.7786 → 0.8657, kappa 0.7015 → 0.9141 |
| CH-3 | additive | 0.3632 | 0.4556 | -25.4483 | a 0.6402 → 0.7509, b 0.7309 → 0.8852, kappa 0.7937 → 0.8177 |

See the [paper](../../paper/main.pdf) for rollout curves and transfer plots.

## Parameter-blind persistence

Repeat frame zero for all future steps. The table reports mean relative L2. [CSV including terminal errors](persistence.csv).

| Dataset | New IC | New coefficients | Joint holdout |
|---|---:|---:|---:|
| AD-1 | 0.8594 | 0.8110 | 0.8324 |
| WAV-1 | 1.4638 | 1.4697 | 1.4650 |
| CH-1 | 0.5765 | 0.5734 | 0.5755 |
| AD-2 | 1.1482 | 1.0755 | 1.0850 |
| WAV-2 | 1.4472 | 1.4551 | 1.4522 |
| CH-2 | 0.5790 | 0.5762 | 0.5785 |
| AD-3 | 1.1773 | 1.0747 | 1.0845 |
| WAV-3 | 1.4462 | 1.4586 | 1.4555 |
| CH-3 | 0.5809 | 0.5769 | 0.5793 |

## Evidence and limitations

The JSON includes per-IC errors and response sums, channel and time curves, failure rates, invariant drift, model sizes and cumulative training costs. Individual trajectory scores and all field snapshots remain in local run directories. Once eight runs finish on a dataset, the cost CSV compares validation at the shortest full training time on that dataset. Empty cells denote unavailable scores. Estimates describe interpolation under one recipe.

- [advdiff-k3-fields-pretrained-s0 field comparison](fields/advdiff-k3-fields-pretrained-s0.png)
- [advdiff-k3-fields-scratch-s0 field comparison](fields/advdiff-k3-fields-scratch-s0.png)
- [ch-k3-fields-pretrained-s0 field comparison](fields/ch-k3-fields-pretrained-s0.png)
- [ch-k3-fields-scratch-s0 field comparison](fields/ch-k3-fields-scratch-s0.png)
- [wave-k3-fields-pretrained-s0 field comparison](fields/wave-k3-fields-pretrained-s0.png)
- [wave-k3-fields-scratch-s0 field comparison](fields/wave-k3-fields-scratch-s0.png)
