"""Experiment orchestration: configuration, data splits, training, evaluation, analysis.

Directory layout of one experiment::

    experiments/<name>_<timestamp>/
        config.json                 resolved configuration (re-runnable)
        reproducibility.json        versions, platform, seeds, config hash
        status.json                 current phase
        test_sets/                  every held-out map set (JSON) + manifest.json
        runs/<agent>_seed<k>/       training artifacts (see training.py) + eval_episodes.csv
        results/                    aggregated CSVs, statistics, summary.md
        figures/                    exported figures

Command line::

    python experiment_manager.py run     --config configs/example_experiment.yaml
    python experiment_manager.py resume  --exp-dir experiments/<dir>
    python experiment_manager.py analyze --exp-dir experiments/<dir>

Experiments (see README): E1 training performance, E2 unseen IID maps, E3
obstacle-density shift, E4 grid-size (structural) shift, E5 multiple seeds.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import yaml

from agents import AGENT_TYPES, PPOHyperparameters
from curriculum import CurriculumConfig
from environment import GridMap, RewardConfig
from environment_generator import (EnvironmentGenerator, GeneratorConfig, derive_seed, hashes_of, load_maps,
                                   save_maps)

ROOT = Path(__file__).resolve().parent
DEFAULT_EXPERIMENTS_DIR = ROOT / "experiments"

DEFAULT_CONFIG: dict[str, Any] = {
    "name": "experiment",
    "description": "",
    "master_seed": 2026,
    "seeds": [0, 1, 2, 3, 4],
    "agents": ["A", "B", "C"],
    "total_timesteps": 200_000,
    "eval_freq": 10_000,
    "checkpoint_freq": 50_000,
    "n_workers": 4,
    "torch_threads": 1,
    "fixed_map_per_seed": False,
    "evaluate_model": "final",  # "final" (equal budget) or "best_val"
    "environment": {
        "max_grid_size": 12,
        "obs_mode": "egocentric",
        "max_steps_multiplier": 4.0,
        "rewards": RewardConfig().to_dict(),
    },
    "train_distribution": GeneratorConfig().to_dict(),
    "curriculum": {
        "window": 100,
        "success_threshold": 0.8,
        "min_episodes_per_level": 200,
        "forced_advance_fractions": [0.15, 0.30, 0.45],
        "levels": [],  # empty -> curriculum.default_levels(train_distribution)
    },
    "ppo": PPOHyperparameters().to_dict(),
    "evaluation": {
        "deterministic": True,
        "episodes_per_map": 1,
        "n_validation_maps": 50,
        "n_train_dist_maps": 100,
        "n_test_maps": 200,
        "n_maps_per_condition": 100,
        "density_shift": [0.20, 0.30, 0.35, 0.40, 0.45],
        "size_shift": [6, 8, 10, 12],
        "sample_efficiency_threshold": 0.5,
    },
}


# ------------------------------------------------------------------ config IO
def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path) -> dict:
    text = Path(path).read_text()
    user = yaml.safe_load(text) if str(path).endswith((".yml", ".yaml")) else json.loads(text)
    return resolve_config(user)


def resolve_config(user: dict) -> dict:
    cfg = deep_update(DEFAULT_CONFIG, user or {})
    for a in cfg["agents"]:
        if a not in AGENT_TYPES:
            raise ValueError(f"Unknown agent {a}")
    S = cfg["environment"]["max_grid_size"]
    bad = [s for s in list(cfg["evaluation"]["size_shift"]) + list(cfg["train_distribution"]["sizes"]) if s > S]
    if bad:
        raise ValueError(f"Grid sizes {bad} exceed max_grid_size={S}: unsupported by the observation architecture")
    return cfg


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def env_kwargs_from(cfg: dict) -> dict[str, Any]:
    e = cfg["environment"]
    return {
        "max_grid_size": e["max_grid_size"],
        "obs_mode": e["obs_mode"],
        "max_steps_multiplier": e["max_steps_multiplier"],
        "reward_config": RewardConfig(**e["rewards"]),
    }


def reproducibility_info(cfg: dict) -> dict[str, Any]:
    import gymnasium, matplotlib, scipy, stable_baselines3, torch  # noqa: E401
    return {
        "created": datetime.now().isoformat(timespec="seconds"),
        "config_hash": config_hash(cfg),
        "master_seed": cfg["master_seed"],
        "seeds": cfg["seeds"],
        "ppo_seed_rule": "ppo_seed = derive_seed(master_seed, 'train', seed_index) - shared by A/B/C for the same index",
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": {
            "numpy": np.__version__, "pandas": pd.__version__, "torch": torch.__version__,
            "gymnasium": gymnasium.__version__, "stable_baselines3": stable_baselines3.__version__,
            "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
        },
        "torch_threads_per_run": cfg["torch_threads"],
        "command": " ".join(sys.argv),
        "note": "Bitwise reproducibility of PyTorch training is only guaranteed on the same hardware/software stack.",
    }


# --------------------------------------------------------------- experiment
class Experiment:
    """Handle to an experiment directory."""

    def __init__(self, exp_dir: str | Path) -> None:
        self.dir = Path(exp_dir)
        self.config = json.loads((self.dir / "config.json").read_text())

    # ---------------------------------------------------------------- paths
    @property
    def test_dir(self) -> Path:
        return self.dir / "test_sets"

    @property
    def results_dir(self) -> Path:
        return self.dir / "results"

    @property
    def figures_dir(self) -> Path:
        return self.dir / "figures"

    def run_dir(self, agent: str, seed: int) -> Path:
        return self.dir / "runs" / f"{agent}_seed{seed}"

    def ppo_seed(self, seed: int) -> int:
        return derive_seed(self.config["master_seed"], "train", seed)

    # --------------------------------------------------------------- status
    def set_status(self, phase: str, **extra) -> None:
        (self.dir / "status.json").write_text(json.dumps({"phase": phase, "time": time.time(), **extra}, indent=2))

    def status(self) -> dict:
        p = self.dir / "status.json"
        return json.loads(p.read_text()) if p.exists() else {"phase": "unknown"}

    def runs(self) -> list[tuple[str, int]]:
        return [(a, s) for a in self.config["agents"] for s in self.config["seeds"]]

    def completed_runs(self) -> list[tuple[str, int]]:
        return [(a, s) for a, s in self.runs() if (self.run_dir(a, s) / "run_summary.json").exists()]

    def all_run_dirs(self) -> list[Path]:
        """Every run directory with a trained model (including dashboard-trained runs)."""
        d = self.dir / "runs"
        return sorted(p for p in d.glob("*") if (p / "model_final.zip").exists()) if d.exists() else []

    # ------------------------------------------------------------- data splits
    def suites(self) -> dict[str, Any]:
        manifest = json.loads((self.test_dir / "manifest.json").read_text())
        return manifest

    def load_suite(self, name: str) -> list[GridMap]:
        return load_maps(self.test_dir / f"{name}.json")[0]

    def heldout_hashes(self) -> set[str]:
        return set(self.suites()["heldout_hashes"])

    def fixed_map(self, seed: int) -> GridMap:
        name = f"fixed_map_seed{seed}" if self.config["fixed_map_per_seed"] else "fixed_map"
        return self.load_suite(name)[0]

    def evaluation_suites(self) -> list[tuple[str, str, str]]:
        """(experiment, condition, file stem) triples evaluated for every run."""
        out = [("train_dist", "own_training_distribution", "train_dist"), ("E2_iid", "iid", "test_iid")]
        for d in self.config["evaluation"]["density_shift"]:
            out.append(("E3_density", f"{d:.2f}", f"test_density_{d:.2f}"))
        for s in self.config["evaluation"]["size_shift"]:
            out.append(("E4_size", f"{int(s)}", f"test_size_{int(s)}"))
        return out


def prepare_experiment(cfg: dict, root: str | Path = DEFAULT_EXPERIMENTS_DIR, exp_dir: Optional[str | Path] = None) -> Experiment:
    """Create the experiment directory and generate all held-out map sets."""
    cfg = resolve_config(cfg)
    if exp_dir is None:
        exp_dir = Path(root) / f"{cfg['name']}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    exp_dir = Path(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    (exp_dir / "reproducibility.json").write_text(json.dumps(reproducibility_info(cfg), indent=2))
    exp = Experiment(exp_dir)
    _generate_suites(exp)
    exp.set_status("prepared")
    return exp


def _generate_suites(exp: Experiment) -> None:
    cfg, ms = exp.config, exp.config["master_seed"]
    ev = cfg["evaluation"]
    train = GeneratorConfig.from_dict(cfg["train_distribution"])
    heldout: set[str] = set()
    manifest: dict[str, Any] = {"suites": {}}

    def make(name: str, gcfg: GeneratorConfig, n: int, add_to_heldout: bool, kind: str, **meta) -> list[GridMap]:
        gen = EnvironmentGenerator(gcfg, excluded_hashes=heldout)
        maps = gen.generate_set(n, derive_seed(ms, "suite", name))
        save_maps(maps, exp.test_dir / f"{name}.json", {"generator": gcfg.to_dict(), "kind": kind, **meta})
        manifest["suites"][name] = {
            "kind": kind, "n_maps": len(maps), "generator": gcfg.to_dict(),
            "seed": derive_seed(ms, "suite", name), "mean_density": float(np.mean([m.density for m in maps])),
            "mean_optimal_steps": float(np.mean([m.optimal_steps() for m in maps])), **meta,
        }
        if add_to_heldout:
            heldout.update(hashes_of(maps))
        return maps

    # Held-out test suites first (each disjoint from those before it), then validation.
    make("test_iid", train, ev["n_test_maps"], True, "test", experiment="E2_iid")
    for d in ev["density_shift"]:
        g = GeneratorConfig.from_dict({**train.to_dict(), "density_range": [d, d]})
        make(f"test_density_{d:.2f}", g, ev["n_maps_per_condition"], True, "test", experiment="E3_density", density=d)
    for s in ev["size_shift"]:
        g = GeneratorConfig.from_dict({**train.to_dict(), "sizes": [int(s)]})
        make(f"test_size_{int(s)}", g, ev["n_maps_per_condition"], True, "test", experiment="E4_size", size=int(s))
    make("validation", train, ev["n_validation_maps"], True, "validation")
    # In-distribution reference maps (not held out: they represent the training distribution).
    make("train_dist", train, ev["n_train_dist_maps"], False, "train_reference")
    # Agent A's fixed training map(s): drawn from the training distribution, never a held-out map.
    if cfg["fixed_map_per_seed"]:
        for s in cfg["seeds"]:
            make(f"fixed_map_seed{s}", train, 1, False, "fixed_training_map")
    else:
        make("fixed_map", train, 1, False, "fixed_training_map")

    # Integrity: pairwise disjointness of all held-out suites.
    names = [n for n, m in manifest["suites"].items() if m["kind"] in ("test", "validation")]
    sets = {n: hashes_of(exp.load_suite(n)) for n in names}
    overlaps = {f"{a}|{b}": len(sets[a] & sets[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    manifest["heldout_hashes"] = sorted(heldout)
    manifest["integrity"] = {
        "pairwise_heldout_overlaps": overlaps,
        "all_heldout_disjoint": all(v == 0 for v in overlaps.values()),
        "train_reference_overlap_with_heldout": len(hashes_of(exp.load_suite("train_dist")) & heldout),
    }
    (exp.test_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


# ---------------------------------------------------------------- training
def build_run_config(exp: Experiment, agent: str, seed: int, total_timesteps: Optional[int] = None,
                     ppo_overrides: Optional[dict] = None, verbose: int = 0):
    from training import RunConfig
    cfg = exp.config
    train = GeneratorConfig.from_dict(cfg["train_distribution"])
    return RunConfig(
        agent_type=agent,
        seed=exp.ppo_seed(seed),
        total_timesteps=int(total_timesteps or cfg["total_timesteps"]),
        hyperparameters=PPOHyperparameters.from_dict({**cfg["ppo"], **(ppo_overrides or {})}),
        train_generator=train,
        env_kwargs=env_kwargs_from(cfg),
        validation_maps=exp.load_suite("validation"),
        excluded_hashes=exp.heldout_hashes(),
        fixed_map=exp.fixed_map(seed) if agent == "A" else None,
        curriculum=CurriculumConfig.from_dict(cfg["curriculum"], train) if agent == "C" else None,
        eval_freq=cfg["eval_freq"],
        checkpoint_freq=cfg["checkpoint_freq"],
        torch_threads=cfg["torch_threads"],
        verbose=verbose,
    )


def _train_job(exp_dir: str, agent: str, seed: int) -> dict:
    from training import train_agent
    exp = Experiment(exp_dir)
    rc = build_run_config(exp, agent, seed)
    summary = train_agent(rc, exp.run_dir(agent, seed))
    summary["seed_index"] = seed
    (exp.run_dir(agent, seed) / "run_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def train_all(exp: Experiment, n_workers: Optional[int] = None, log: Callable[[str], None] = print) -> None:
    todo = [r for r in exp.runs() if r not in exp.completed_runs()]
    n_workers = max(1, int(n_workers or exp.config["n_workers"]))
    exp.set_status("training", total_runs=len(exp.runs()), remaining=len(todo))
    log(f"Training {len(todo)} runs with {n_workers} worker(s)")
    if n_workers == 1:
        for a, s in todo:
            log(f"  -> {a} seed {s}")
            _train_job(str(exp.dir), a, s)
            exp.set_status("training", total_runs=len(exp.runs()), remaining=len(exp.runs()) - len(exp.completed_runs()))
        return
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = {pool.submit(_train_job, str(exp.dir), a, s): (a, s) for a, s in todo}
        for f in as_completed(futs):
            a, s = futs[f]
            try:
                r = f.result()
                log(f"  done {a} seed {s}: final val success {r['final_val_success_rate']:.3f} "
                    f"({r['actual_timesteps']} steps, {r['wall_time_s']:.0f}s)")
            except Exception:
                log(f"  FAILED {a} seed {s}:\n{traceback.format_exc()}")
            exp.set_status("training", total_runs=len(exp.runs()), remaining=len(exp.runs()) - len(exp.completed_runs()))


# --------------------------------------------------------------- evaluation
def load_model(path: str | Path):
    from stable_baselines3 import PPO
    return PPO.load(str(path), device="cpu")


def evaluate_run(exp: Experiment, run_dir: Path, agent: str, seed: int) -> pd.DataFrame:
    from evaluation import evaluate_on_maps
    import torch
    torch.set_num_threads(max(1, exp.config["torch_threads"]))
    which = "model_best_val.zip" if exp.config["evaluate_model"] == "best_val" else "model_final.zip"
    model = load_model(run_dir / which)
    ev, kw = exp.config["evaluation"], env_kwargs_from(exp.config)
    frames = []
    for experiment, condition, stem in exp.evaluation_suites():
        if experiment == "train_dist" and agent == "A":
            maps = [exp.fixed_map(seed)]  # Agent A's training distribution is its single map
        else:
            maps = exp.load_suite(stem)
        df = evaluate_on_maps(model, maps, kw, ev["deterministic"], ev["episodes_per_map"],
                              seed=derive_seed(exp.config["master_seed"], "eval", stem))
        df.insert(0, "condition", condition)
        df.insert(0, "experiment", experiment)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "seed", seed)
    out.insert(0, "agent", agent)
    out.to_csv(run_dir / "eval_episodes.csv", index=False)
    return out


def _eval_job(exp_dir: str, agent: str, seed: int) -> str:
    exp = Experiment(exp_dir)
    evaluate_run(exp, exp.run_dir(agent, seed), agent, seed)
    return f"{agent}_seed{seed}"


def evaluate_random_baseline(exp: Experiment) -> pd.DataFrame:
    """Uniform-random policy on the same test suites (reference only, not an agent)."""
    from evaluation import RandomPolicy, evaluate_on_maps
    kw, frames = env_kwargs_from(exp.config), []
    for experiment, condition, stem in exp.evaluation_suites():
        if experiment == "train_dist":
            continue
        df = evaluate_on_maps(RandomPolicy(derive_seed(exp.config["master_seed"], "random", stem)),
                              exp.load_suite(stem), kw, deterministic=False)
        df.insert(0, "condition", condition)
        df.insert(0, "experiment", experiment)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(exp.results_dir / "random_baseline_episodes.csv", index=False)
    return out


def evaluate_all(exp: Experiment, n_workers: Optional[int] = None, log: Callable[[str], None] = print) -> None:
    exp.results_dir.mkdir(exist_ok=True)
    done = exp.completed_runs()
    exp.set_status("evaluating", runs=len(done))
    n_workers = max(1, int(n_workers or exp.config["n_workers"]))
    log(f"Evaluating {len(done)} runs on {len(exp.evaluation_suites())} map sets")
    if n_workers == 1:
        for a, s in done:
            _eval_job(str(exp.dir), a, s)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for f in as_completed([pool.submit(_eval_job, str(exp.dir), a, s) for a, s in done]):
                log(f"  evaluated {f.result()}")
    evaluate_random_baseline(exp)


# ----------------------------------------------------------------- analysis
def _concat_run_files(exp: Experiment, filename: str) -> Optional[pd.DataFrame]:
    frames = []
    for a, s in exp.completed_runs():
        p = exp.run_dir(a, s) / filename
        if p.exists() and p.stat().st_size > 0:
            df = pd.read_csv(p)
            if "agent" not in df.columns:
                df.insert(0, "seed", s)
                df.insert(0, "agent", a)
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else None


def analyze(exp: Experiment, log: Callable[[str], None] = print) -> dict[str, pd.DataFrame]:
    """Aggregate run outputs and compute all metrics and statistics (measured data only)."""
    from metrics import SEED_METRICS, generalization_gap, per_seed_summary, sample_efficiency_table
    from statistical_analysis import descriptive_table, omnibus_tests, pairwise_comparisons
    exp.set_status("analyzing")
    R = exp.results_dir
    R.mkdir(exist_ok=True)
    out: dict[str, pd.DataFrame] = {}

    for name, fn in [("training_episodes", "training_episodes.csv"), ("validation_curves", "validation_curve.csv"),
                     ("curriculum_events", "curriculum_events.csv"), ("episodes", "eval_episodes.csv")]:
        df = _concat_run_files(exp, fn)
        if df is not None:
            df.to_csv(R / f"{name}.csv", index=False)
            out[name] = df

    summaries = [json.loads((exp.run_dir(a, s) / "run_summary.json").read_text()) | {"agent": a, "seed_index": s}
                 for a, s in exp.completed_runs()]
    if summaries:
        out["run_summaries"] = pd.DataFrame(summaries).drop(columns=["hyperparameters"], errors="ignore")
        out["run_summaries"].to_csv(R / "run_summaries.csv", index=False)

    if "episodes" not in out:
        log("No evaluation episodes found; analysis limited to training data.")
        exp.set_status("analyzed_partial")
        return out

    seed_df = per_seed_summary(out["episodes"])
    seed_df.to_csv(R / "seed_summary.csv", index=False)
    out["seed_summary"] = seed_df

    gap = generalization_gap(seed_df)
    gap.insert(0, "experiment", "gap")
    gap.insert(1, "condition", "train_vs_iid")
    gap.to_csv(R / "generalization_gap.csv", index=False)
    out["generalization_gap"] = gap

    stat_frames = [seed_df]
    if "validation_curves" in out:
        se = sample_efficiency_table(out["validation_curves"], exp.config["evaluation"]["sample_efficiency_threshold"])
        se.insert(0, "experiment", "E1_training")
        se.insert(1, "condition", "validation")
        se.to_csv(R / "sample_efficiency.csv", index=False)
        out["sample_efficiency"] = se
        stat_frames.append(se)
    stat_frames.append(gap)

    metric_cols = SEED_METRICS + ["gap_reward", "gap_success", "steps_to_threshold", "val_auc", "final_val_success"]
    long = pd.concat(stat_frames, ignore_index=True)
    desc = descriptive_table(long, metric_cols)
    desc = desc[desc["n"] > 0]
    pair = pairwise_comparisons(long, metric_cols)
    pair = pair[(pair["n_1"] > 0) & (pair["n_2"] > 0)] if len(pair) else pair
    omni = omnibus_tests(long, metric_cols)
    desc.to_csv(R / "stats_descriptive.csv", index=False)
    pair.to_csv(R / "stats_pairwise.csv", index=False)
    omni.to_csv(R / "stats_omnibus.csv", index=False)
    out.update(stats_descriptive=desc, stats_pairwise=pair, stats_omnibus=omni)

    (R / "summary.md").write_text(build_summary_markdown(exp, out))
    exp.set_status("complete", completed_runs=len(exp.completed_runs()), total_runs=len(exp.runs()))
    log(f"Analysis written to {R}")
    return out


def build_summary_markdown(exp: Experiment, out: dict[str, pd.DataFrame]) -> str:
    """Plain-language summary generated strictly from measured results."""
    cfg = exp.config
    lines = [f"# Experiment summary: {cfg['name']}", "",
             f"*Generated {datetime.now().isoformat(timespec='seconds')} from measured results in `{exp.dir.name}`.*", "",
             "## Configuration", "",
             f"- Agents: {', '.join(cfg['agents'])}; seeds: {cfg['seeds']} (master seed {cfg['master_seed']})",
             f"- Interaction budget per run: {cfg['total_timesteps']:,} environment steps",
             f"- Training distribution: sizes {cfg['train_distribution']['sizes']}, density {cfg['train_distribution']['density_range']}",
             f"- Observation: {cfg['environment']['obs_mode']}, max grid size {cfg['environment']['max_grid_size']}",
             f"- Evaluated model: {cfg['evaluate_model']}, deterministic={cfg['evaluation']['deterministic']}", ""]
    rs = out.get("run_summaries")
    if rs is not None:
        lines += ["## Runs", "", f"- Completed runs: {len(rs)} / {len(exp.runs())}",
                  f"- Actual steps per run: {sorted(rs['actual_timesteps'].unique().tolist())}",
                  f"- Held-out overlap with training maps (all runs): {int(rs['heldout_overlap_count'].sum())}", ""]
    desc = out.get("stats_descriptive")
    if desc is not None and len(desc):
        lines += ["## Success rate (mean across seeds, 95% CI)", "", "| Experiment | Condition | Agent | n | Mean | 95% CI |",
                  "|---|---|---|---|---|---|"]
        d = desc[desc["metric"] == "success_rate"]
        for _, r in d.iterrows():
            ci = f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]" if np.isfinite(r["ci_low"]) else "n/a"
            lines.append(f"| {r['experiment']} | {r['condition']} | {r['agent']} | {int(r['n'])} | {r['mean']:.3f} | {ci} |")
        g = desc[desc["metric"] == "gap_reward"]
        if len(g):
            lines += ["", "## Generalization gap G = R_train - R_test (reward)", "", "| Agent | n | Mean G | 95% CI |", "|---|---|---|---|"]
            for _, r in g.iterrows():
                ci = f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]" if np.isfinite(r["ci_low"]) else "n/a"
                lines.append(f"| {r['agent']} | {int(r['n'])} | {r['mean']:.3f} | {ci} |")
    pair = out.get("stats_pairwise")
    if pair is not None and len(pair):
        p = pair[pair["metric"].isin(["success_rate", "gap_reward"])]
        lines += ["", "## Pairwise comparisons (Welch t-test, Holm-corrected; success rate and reward gap)", "",
                  "| Experiment | Condition | Metric | Comparison | Mean diff | Hedges g | p (Holm) | Verdict |",
                  "|---|---|---|---|---|---|---|---|"]
        for _, r in p.iterrows():
            pv = f"{r['welch_p_holm']:.4f}" if np.isfinite(r["welch_p_holm"]) else "n/a"
            gv = f"{r['hedges_g']:.2f}" if np.isfinite(r["hedges_g"]) else "n/a"
            lines.append(f"| {r['experiment']} | {r['condition']} | {r['metric']} | {r['group_1']} vs {r['group_2']} | "
                         f"{r['mean_diff']:.3f} | {gv} | {pv} | {r['verdict']} |")
    lines += ["", "## Caveats", "",
              f"- E4 (grid size): the architecture supports maps up to {cfg['environment']['max_grid_size']}x"
              f"{cfg['environment']['max_grid_size']} only; larger maps are not evaluated. With egocentric "
              "observations the input is translation-invariant, but sizes not seen in training still change the "
              "visible boundary layout and episode limits, so results there measure transfer, not invariance.",
              "- Agent A's R_train is measured on its single fixed map; Agents B/C's on fresh maps from the training distribution.",
              "- With a small number of seeds, non-significant differences are not evidence of equivalence.", ""]
    return "\n".join(lines)


def run_experiment(cfg: dict, root: str | Path = DEFAULT_EXPERIMENTS_DIR, n_workers: Optional[int] = None,
                   exp_dir: Optional[str | Path] = None, log: Callable[[str], None] = print) -> Experiment:
    exp = Experiment(exp_dir) if exp_dir and (Path(exp_dir) / "config.json").exists() else prepare_experiment(cfg, root, exp_dir)
    log(f"Experiment directory: {exp.dir}")
    t0 = time.time()
    train_all(exp, n_workers, log)
    evaluate_all(exp, n_workers, log)
    analyze(exp, log)
    log(f"Finished in {time.time() - t0:.0f}s")
    return exp


def list_experiments(root: str | Path = DEFAULT_EXPERIMENTS_DIR) -> list[Path]:
    root = Path(root)
    if not root.exists():
        return []
    return sorted((p for p in root.iterdir() if (p / "config.json").exists()), key=lambda p: p.stat().st_mtime, reverse=True)


def load_results(exp: Experiment) -> dict[str, pd.DataFrame]:
    out = {}
    if exp.results_dir.exists():
        for p in exp.results_dir.glob("*.csv"):
            if p.stat().st_size > 0:
                out[p.stem] = pd.read_csv(p)
    return out


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--config", required=True); p.add_argument("--root", default=str(DEFAULT_EXPERIMENTS_DIR))
    p = sub.add_parser("run"); p.add_argument("--config", required=True); p.add_argument("--root", default=str(DEFAULT_EXPERIMENTS_DIR))
    p.add_argument("--workers", type=int); p.add_argument("--exp-dir")
    for c in ("resume", "evaluate", "analyze"):
        p = sub.add_parser(c); p.add_argument("--exp-dir", required=True); p.add_argument("--workers", type=int)
    a = ap.parse_args(argv)
    log = lambda m: print(m, flush=True)  # noqa: E731
    if a.cmd == "prepare":
        print(prepare_experiment(load_config(a.config), a.root).dir)
    elif a.cmd == "run":
        cfg = load_config(a.config) if not (a.exp_dir and (Path(a.exp_dir) / "config.json").exists()) else {}
        run_experiment(cfg, a.root, a.workers, a.exp_dir, log)
    elif a.cmd == "resume":
        exp = Experiment(a.exp_dir)
        train_all(exp, a.workers, log); evaluate_all(exp, a.workers, log); analyze(exp, log)
    elif a.cmd == "evaluate":
        exp = Experiment(a.exp_dir); evaluate_all(exp, a.workers, log); analyze(exp, log)
    elif a.cmd == "analyze":
        analyze(Experiment(a.exp_dir), log)


if __name__ == "__main__":
    main()
