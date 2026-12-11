# Experiment summary: rl_generalization_main

*Generated 2026-12-11T16:18:47 from measured results in `rl_generalization_main`.*

## Configuration

- Agents: A, B, C; seeds: [0, 1, 2, 3, 4] (master seed 2026)
- Interaction budget per run: 300,000 environment steps
- Training distribution: sizes [10], density [0.1, 0.3]
- Observation: egocentric, max grid size 12
- Evaluated model: final, deterministic=True

## Runs

- Completed runs: 15 / 15
- Actual steps per run: [301056]
- Held-out overlap with training maps (all runs): 0

## Success rate (mean across seeds, 95% CI)

| Experiment | Condition | Agent | n | Mean | 95% CI |
|---|---|---|---|---|---|
| E2_iid | iid | A | 5 | 0.035 | [0.031, 0.039] |
| E2_iid | iid | B | 5 | 0.804 | [0.766, 0.842] |
| E2_iid | iid | C | 5 | 0.798 | [0.748, 0.848] |
| E3_density | 0.20 | A | 5 | 0.030 | [0.030, 0.030] |
| E3_density | 0.20 | B | 5 | 0.768 | [0.744, 0.792] |
| E3_density | 0.20 | C | 5 | 0.780 | [0.744, 0.816] |
| E3_density | 0.30 | A | 5 | 0.018 | [0.004, 0.032] |
| E3_density | 0.30 | B | 5 | 0.640 | [0.578, 0.702] |
| E3_density | 0.30 | C | 5 | 0.616 | [0.559, 0.673] |
| E3_density | 0.35 | A | 5 | 0.050 | [0.050, 0.050] |
| E3_density | 0.35 | B | 5 | 0.622 | [0.586, 0.658] |
| E3_density | 0.35 | C | 5 | 0.622 | [0.602, 0.642] |
| E3_density | 0.40 | A | 5 | 0.010 | [0.010, 0.010] |
| E3_density | 0.40 | B | 5 | 0.616 | [0.590, 0.642] |
| E3_density | 0.40 | C | 5 | 0.582 | [0.540, 0.624] |
| E3_density | 0.45 | A | 5 | 0.034 | [0.023, 0.045] |
| E3_density | 0.45 | B | 5 | 0.612 | [0.585, 0.639] |
| E3_density | 0.45 | C | 5 | 0.614 | [0.580, 0.648] |
| E4_size | 10 | A | 5 | 0.046 | [0.039, 0.053] |
| E4_size | 10 | B | 5 | 0.786 | [0.747, 0.825] |
| E4_size | 10 | C | 5 | 0.804 | [0.770, 0.838] |
| E4_size | 12 | A | 5 | 0.016 | [0.009, 0.023] |
| E4_size | 12 | B | 5 | 0.692 | [0.654, 0.730] |
| E4_size | 12 | C | 5 | 0.670 | [0.618, 0.722] |
| E4_size | 6 | A | 5 | 0.046 | [0.015, 0.077] |
| E4_size | 6 | B | 5 | 0.928 | [0.900, 0.956] |
| E4_size | 6 | C | 5 | 0.912 | [0.896, 0.928] |
| E4_size | 8 | A | 5 | 0.048 | [0.042, 0.054] |
| E4_size | 8 | B | 5 | 0.824 | [0.789, 0.859] |
| E4_size | 8 | C | 5 | 0.846 | [0.823, 0.869] |
| train_dist | own_training_distribution | A | 5 | 1.000 | [1.000, 1.000] |
| train_dist | own_training_distribution | B | 5 | 0.784 | [0.760, 0.808] |
| train_dist | own_training_distribution | C | 5 | 0.792 | [0.741, 0.843] |

## Generalization gap G = R_train - R_test (reward)

| Agent | n | Mean G | 95% CI |
|---|---|---|---|
| A | 5 | 5.894 | [5.874, 5.915] |
| B | 5 | -0.055 | [-0.212, 0.103] |
| C | 5 | -0.056 | [-0.203, 0.091] |

## Pairwise comparisons (Welch t-test, Holm-corrected; success rate and reward gap)

| Experiment | Condition | Metric | Comparison | Mean diff | Hedges g | p (Holm) | Verdict |
|---|---|---|---|---|---|---|---|
| E2_iid | iid | success_rate | A vs B | -0.769 | -32.00 | 0.0000 | significant |
| E2_iid | iid | success_rate | A vs C | -0.763 | -24.03 | 0.0000 | significant |
| E2_iid | iid | success_rate | B vs C | 0.006 | 0.15 | 0.7982 | not significant |
| E3_density | 0.20 | success_rate | A vs B | -0.738 | -49.01 | 0.0000 | significant |
| E3_density | 0.20 | success_rate | A vs C | -0.750 | -32.86 | 0.0000 | significant |
| E3_density | 0.20 | success_rate | B vs C | -0.012 | -0.44 | 0.4677 | not significant |
| E3_density | 0.30 | success_rate | A vs B | -0.622 | -15.52 | 0.0000 | significant |
| E3_density | 0.30 | success_rate | A vs C | -0.598 | -16.29 | 0.0000 | significant |
| E3_density | 0.30 | success_rate | B vs C | 0.024 | 0.45 | 0.4509 | not significant |
| E3_density | 0.35 | success_rate | A vs B | -0.572 | -25.52 | 0.0000 | significant |
| E3_density | 0.35 | success_rate | A vs C | -0.572 | -44.47 | 0.0000 | significant |
| E3_density | 0.35 | success_rate | B vs C | 0.000 | 0.00 | 1.0000 | not significant |
| E3_density | 0.40 | success_rate | A vs B | -0.606 | -37.33 | 0.0000 | significant |
| E3_density | 0.40 | success_rate | A vs C | -0.572 | -21.36 | 0.0000 | significant |
| E3_density | 0.40 | success_rate | B vs C | 0.034 | 1.09 | 0.1017 | not significant |
| E3_density | 0.45 | success_rate | A vs B | -0.578 | -31.48 | 0.0000 | significant |
| E3_density | 0.45 | success_rate | A vs C | -0.580 | -26.03 | 0.0000 | significant |
| E3_density | 0.45 | success_rate | B vs C | -0.002 | -0.07 | 0.9006 | not significant |
| E4_size | 10 | success_rate | A vs B | -0.740 | -29.74 | 0.0000 | significant |
| E4_size | 10 | success_rate | A vs C | -0.758 | -35.12 | 0.0000 | significant |
| E4_size | 10 | success_rate | B vs C | -0.018 | -0.56 | 0.3595 | not significant |
| E4_size | 12 | success_rate | A vs B | -0.676 | -28.02 | 0.0000 | significant |
| E4_size | 12 | success_rate | A vs C | -0.654 | -19.80 | 0.0000 | significant |
| E4_size | 12 | success_rate | B vs C | 0.022 | 0.54 | 0.3716 | not significant |
| E4_size | 6 | success_rate | A vs B | -0.882 | -33.22 | 0.0000 | significant |
| E4_size | 6 | success_rate | A vs C | -0.866 | -39.11 | 0.0000 | significant |
| E4_size | 6 | success_rate | B vs C | 0.016 | 0.78 | 0.2194 | not significant |
| E4_size | 8 | success_rate | A vs B | -0.776 | -35.05 | 0.0000 | significant |
| E4_size | 8 | success_rate | A vs C | -0.798 | -54.49 | 0.0000 | significant |
| E4_size | 8 | success_rate | B vs C | -0.022 | -0.84 | 0.1841 | not significant |
| gap | train_vs_iid | gap_reward | A vs B | 5.949 | 59.50 | 0.0000 | significant |
| gap | train_vs_iid | gap_reward | A vs C | 5.951 | 63.59 | 0.0000 | significant |
| gap | train_vs_iid | gap_reward | B vs C | 0.002 | 0.01 | 0.9812 | not significant |
| train_dist | own_training_distribution | success_rate | A vs B | 0.216 | 14.15 | 0.0000 | significant |
| train_dist | own_training_distribution | success_rate | A vs C | 0.208 | 6.50 | 0.0007 | significant |
| train_dist | own_training_distribution | success_rate | B vs C | -0.008 | -0.23 | 0.7071 | not significant |

## Caveats

- E4 (grid size): the architecture supports maps up to 12x12 only; larger maps are not evaluated. With egocentric observations the input is translation-invariant, but sizes not seen in training still change the visible boundary layout and episode limits, so results there measure transfer, not invariance.
- Agent A's R_train is measured on its single fixed map; Agents B/C's on fresh maps from the training distribution.
- With a small number of seeds, non-significant differences are not evidence of equivalence.
