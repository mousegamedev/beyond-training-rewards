# Beyond Training Rewards: RL Generalization Research Application

**Research question.** *To what extent does procedural environment randomization improve the
out-of-distribution (OOD) generalization and robustness of PPO agents in grid-world navigation tasks?*

The application trains three PPO agents with the same implementation (Stable-Baselines3), the same
network and hyper-parameters, and the same interaction budget. Their only difference is the training
environment:

| Agent | Training environment |
|---|---|
| **A: Fixed** | One fixed solvable map, sampled once from the training distribution |
| **B: Procedural** | A new solvable map at every episode (random obstacles, start, target, density) |
| **C: Curriculum** | Procedural maps of increasing difficulty; the final level equals B's distribution |

All agents are then evaluated on the same frozen held-out map sets (E2–E4), across several seeds (E5).

---

## Installation

Python 3.12+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: CPU-only build
pip install -r requirements.txt
```

## Quick start

```bash
# 1. Verify the installation (32 unit/integration tests, ~2 min)
python -m pytest -q

# 2. Pipeline check with a tiny budget (~1 min; results are NOT meaningful)
python experiment_manager.py run --config configs/smoke_test.yaml

# 3. Full research experiment: 3 agents x 5 seeds x 300k steps
python experiment_manager.py run --config configs/example_experiment.yaml --exp-dir experiments/rl_generalization_main

# 4. Dashboard
streamlit run app.py

# 5. TensorBoard training monitoring
tensorboard --logdir experiments/rl_generalization_main/runs
```

Other commands:

```bash
python experiment_manager.py prepare  --config <cfg.yaml>     # create dir + frozen map sets only
python experiment_manager.py resume   --exp-dir <dir>          # train missing runs, evaluate, analyse
python experiment_manager.py evaluate --exp-dir <dir>          # re-evaluate saved models, then analyse
python experiment_manager.py analyze  --exp-dir <dir>          # recompute metrics/statistics only
```

Timing on a 16-core CPU: about 390 environment steps/s per run (single-threaded PyTorch), so one
300k-step run takes about 13–20 minutes. With `n_workers: 8`, the full 15-run experiment finishes in
roughly an hour including evaluation.

---

## Project structure

```
environment.py            Gymnasium GridWorldEnv, GridMap, BFS pathfinding, reward config, rendering
environment_generator.py  Procedural generator (solvability-checked), map sources, seed derivation, map IO
curriculum.py             Curriculum levels, explicit progression rules, scheduler and SB3 callback
agents.py                 Shared PPO hyper-parameters, CNN feature extractor, per-agent map sources
training.py               One training run: callbacks, validation curve, checkpoints, logging, integrity checks
evaluation.py             Deterministic evaluation on fixed map lists, trajectory rollouts, random baseline
metrics.py                Metric definitions (success, gap, sample efficiency, ...)
statistical_analysis.py   CIs, Welch t / Mann-Whitney, ANOVA / Kruskal-Wallis, Holm, Hedges' g, Cliff's delta
visualization.py          All research figures (PNG/PDF), grid rendering
experiment_manager.py     Config handling, data splits, parallel training, evaluation, analysis, CLI
app.py                    Streamlit dashboard (7 pages)
configs/                  example_experiment.yaml (research), smoke_test.yaml (pipeline check)
tests/                    pytest suite (environment, generator, curriculum, metrics/stats, full pipeline)
```

---

## Environment

| Property | Value |
|---|---|
| Actions | 0 up, 1 down, 2 left, 3 right |
| Grid | square, side `sizes` (training default 10), up to `max_grid_size` (default 12) |
| Obstacles | `round(density x h x w)` cells, never on start/target; density ~ U(`density_range`) |
| Start / target | random distinct free cells; BFS shortest path must be at least `min_distance` (default 2) |
| Solvability | every map is verified with breadth-first search before use |
| Episode limit | `max_steps_multiplier x (h + w)` = 80 steps on 10x10 |

**Reward function** (identical for all agents and evaluations):

| Event | Reward |
|---|---|
| Reach the target (terminates) | **+1.00** |
| Every step | **−0.01** |
| Move into an obstacle or the boundary (agent stays) | **−0.05** extra |
| Exceed the episode limit (truncates) | **−0.50** extra |

**Observation and architectural limits.** The default observation is *egocentric*: a
`(3, 2S−1, 2S−1)` window centred on the agent (`S = max_grid_size`), with channels for
obstacle-or-outside, target, and inside-grid. It sees the whole map from any position for any map up to
`S x S`, so the policy is fully observed and translation-invariant. A `global` mode (top-left-padded
`(4, S, S)` canvas) is also available. **Maps larger than `S x S` cannot be represented and are rejected**,
so E4 tests only sizes ≤ `S`, and the application makes no claim about larger maps. Sizes not seen in
training still change the boundary layout and the episode limit, so E4 measures transfer, not built-in
invariance.

**Policy network.** Conv(3x3, 32) → Conv(3x3, 64, stride 2) → Conv(3x3, 64, stride 2) → Linear(128),
then separate 64-unit policy and value heads.

## PPO hyper-parameters (shared)

| | | | |
|---|---|---|---|
| learning_rate 3e-4 | n_steps 256 x 8 envs | batch_size 256 | n_epochs 4 |
| gamma 0.99 | gae_lambda 0.95 | clip_range 0.2 | ent_coef 0.01 |
| vf_coef 0.5 | max_grad_norm 0.5 | features_dim 128 | net_arch [64] |

## Curriculum (Agent C)

The default levels (`curriculum.default_levels`) for the training distribution are density 0.10–0.30:

| Level | Density | Shortest path |
|---|---|---|
| L0-empty-short | 0.00–0.05 | 1–6 |
| L1-sparse | 0.05–0.12 | 2–10 |
| L2-medium | 0.10–0.20 | ≥ 2 |
| L3-target | 0.10–0.30 | ≥ 2 (= Agent B) |

The level advances when **either** rule fires:

1. **Performance:** at least 200 episodes at the current level and rolling success ≥ 0.8 over the last 100.
2. **Budget:** 15% / 30% / 45% of the total budget has been reached for level 0 / 1 / 2.

Rule 2 means C spends at least 55% of its budget on the target distribution. Every change is written to
`curriculum_events.csv` with its timestep, reason and rolling success.

---

## Experimental design

| ID | Experiment | Map set (frozen, identical for all agents) |
|---|---|---|
| E1 | Training performance | training episodes; validation curve on 50 held-out maps every `eval_freq` steps |
| E2 | Unseen-map generalization | `test_iid`: 200 maps from the training distribution |
| E3 | Obstacle-density shift | `test_density_d`: 100 maps at each fixed density 0.20, 0.30 (in-dist.), 0.35, 0.40, 0.45 |
| E4 | Structural generalization | `test_size_n`: 100 maps at each side 6, 8, 10 (training), 12 |
| E5 | Seed reproducibility | 5 independent seeds per agent; seed = unit of statistical analysis |

A uniform random policy is evaluated on the same sets as a reference (`random_baseline_episodes.csv`).
It is not part of the statistical comparisons.

### Integrity guarantees

* **Independent random streams:** every map set and every run derives its seed from `master_seed` and a
  name (`derive_seed`), so training, validation and test generators never share a stream.
* **No train/test overlap:** test sets are generated first, each disjoint from the previous ones, then
  validation. Training map sources reject any map whose content hash is held out. Every run logs the hashes
  of all maps it trained on (`train_map_hashes.txt`) and fails loudly if any overlap is found
  (`heldout_overlap_count`).
* **Identical test sets:** all map sets are saved to `test_sets/*.json` before training, with a manifest of
  pairwise-disjointness checks.
* **Equal budgets:** every run uses `total_timesteps` environment steps. It is rounded up to a multiple of
  `n_steps x n_envs`, which is identical for all agents, and the actual count is recorded.
* **Common initialisation:** the PPO seed for seed index *k* is the same for A, B and C.
* **Evaluation:** greedy actions, the final policy (equal budget) by default, and fixed evaluation seeds.
  Re-evaluation reproduces identical episode tables (tested).
* **No fabricated data:** every table and figure is computed from files on disk. Metrics that cannot be
  computed, such as steps-to-goal with zero successes or a threshold never reached, are reported as
  NaN/"not reached" and never imputed. Custom maps on dashboard page 4 are labelled exploratory.

## Metrics

| Metric | Definition |
|---|---|
| Success / failure rate | fraction of episodes reaching / not reaching the target within the limit |
| Mean episode reward | undiscounted return |
| Mean steps to goal | mean length of *successful* episodes |
| Path efficiency | optimal steps / actual steps (0 for failures) |
| Generalization gap | **G = R_train − R_test**. R_train: A on its fixed map, B/C on 100 fresh training-distribution maps. R_test: E2 set. Same reward scale and grid size on both sides; a success-rate gap is reported too |
| Sample efficiency | first step where validation success ≥ 0.5 (NaN if never), normalized AUC of the validation-success curve, step reaching 90% of final value |

## Statistics

Per-seed aggregates → mean, SD, 95% t-CI; ANOVA and Kruskal–Wallis across agents; pairwise Welch t-tests
and Mann–Whitney U with Holm–Bonferroni correction per (experiment, condition, metric); Hedges' g and
Cliff's δ effect sizes. "Significant" means Holm-adjusted Welch p < 0.05. With 5 seeds per group,
non-significant results are inconclusive, not evidence of equivalence.

---

## Output files (per experiment)

```
config.json, reproducibility.json, status.json
test_sets/{test_iid, test_density_*, test_size_*, validation, train_dist, fixed_map}.json, manifest.json
runs/<A|B|C>_seed<k>/model_final.zip, model_best_val.zip, checkpoints/, tensorboard/,
                    training_episodes.csv, validation_curve.csv, curriculum_events.csv,
                    train_map_hashes.txt, eval_episodes.csv, run_summary.json
results/episodes.csv            every evaluation episode (agent, seed, experiment, condition, map, outcome)
results/seed_summary.csv        per-seed metrics per condition
results/generalization_gap.csv, sample_efficiency.csv, training_episodes.csv, validation_curves.csv
results/stats_descriptive.csv, stats_pairwise.csv, stats_omnibus.csv, summary.md
results/random_baseline_episodes.csv, custom_evals/
figures/*.png, *.pdf
```

## Dashboard pages

1. **Overview:** research objective, experiments, configuration, reward table, measured comparison table.
2. **Environment simulator:** generate maps or load held-out maps, roll out any trained policy, step through or play the episode.
3. **Agent training:** create experiments; train a single agent with live progress and learning curves; launch or resume the full experiment in the background.
4. **Generalization testing:** evaluate selected models on frozen test sets or on custom density/size sets. Maps seen in training are removed automatically.
5. **Results & comparison:** E1–E5 figures, generalization gaps, per-seed results.
6. **Statistical analysis:** descriptives with CIs, omnibus and pairwise tests, effect sizes, significance verdicts.
7. **Export:** CSVs, JSON configuration and reproducibility information, test sets, PNG/PDF figures, summary, model checkpoints.

## Reproducing an experiment

`config.json` in an experiment directory is the fully resolved configuration:

```bash
python experiment_manager.py run --config experiments/<dir>/config.json --exp-dir experiments/<new_dir>
```

This regenerates bit-identical map sets (tested) and retrains with the same seeds. Training is bitwise
reproducible only on the same hardware and software stack; `reproducibility.json` records versions and
platform.

## Known limitations

* Grid sizes above `max_grid_size` are unsupported by design (see *Observation*).
* Agent A's "training distribution" is a single map, so its R_train comes from one deterministic episode.
* A 300k-step budget is modest. Conclusions apply to this budget, and longer training may change the ranking.
* On Windows, if the project sits in a very deep folder, fontTools' compiled modules can fail to load
  (path > 260 characters). PDF export then falls back to a 300-dpi raster PDF. Enabling Windows long paths
  or using a shorter folder restores vector PDFs.
