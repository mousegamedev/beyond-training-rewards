"""Metric definitions.

Unit of analysis
----------------
Episode-level results are first aggregated **per (agent, seed, condition)**;
statistics across seeds are then computed on those per-seed values. This treats
the independent training run (seed) as the experimental unit.

Definitions
-----------
* success rate          – fraction of episodes that reach the target
* failure rate          – ``1 - success rate`` (timeouts; the agent can never die)
* mean episode reward   – mean undiscounted return
* mean steps to goal    – mean episode length over *successful* episodes only
                          (NaN if no episode succeeded – never imputed)
* path efficiency       – mean of ``optimal_steps / steps`` (0 for failures)
* generalization gap    – ``G = R_train - R_test`` where ``R_train`` is the mean
                          reward on the agent's own training distribution
                          (Agent A: its fixed map; Agents B/C: held-out-free maps
                          from the training generator) and ``R_test`` is the mean
                          reward on the unseen IID test set. The same reward
                          function and map size are used for both, so the scales
                          are comparable. A success-rate gap is reported too.
* sample efficiency     – (i) first timestep at which the validation success
                          rate reaches a threshold (NaN = never reached),
                          (ii) normalized area under the validation success curve.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

SEED_METRICS = ["success_rate", "failure_rate", "mean_reward", "mean_steps_to_goal",
                "mean_steps", "path_efficiency", "collisions_per_episode"]
METRIC_LABELS = {
    "success_rate": "Success rate",
    "failure_rate": "Failure rate",
    "mean_reward": "Mean episode reward",
    "mean_steps_to_goal": "Mean steps to goal (successful episodes)",
    "mean_steps": "Mean episode length",
    "path_efficiency": "Path efficiency (optimal / actual)",
    "collisions_per_episode": "Collisions per episode",
    "gap_reward": "Generalization gap G (reward)",
    "gap_success": "Generalization gap (success rate)",
    "steps_to_threshold": "Steps to validation threshold",
    "val_auc": "Normalized AUC of validation success",
    "final_val_success": "Final validation success",
    "val_success_rate": "Validation success rate",
    "val_mean_reward": "Validation mean reward",
    "val_mean_steps": "Validation mean episode length",
}


def summarize_episodes(df: pd.DataFrame) -> dict[str, float]:
    """Aggregate one group of episodes into scalar metrics."""
    succ = df["success"].astype(bool)
    return {
        "n_episodes": int(len(df)),
        "success_rate": float(succ.mean()),
        "failure_rate": float(1.0 - succ.mean()),
        "mean_reward": float(df["reward"].mean()),
        "mean_steps_to_goal": float(df.loc[succ, "steps"].mean()) if succ.any() else float("nan"),
        "mean_steps": float(df["steps"].mean()),
        "path_efficiency": float(df["path_efficiency"].mean()) if "path_efficiency" in df else float("nan"),
        "collisions_per_episode": float(df["collisions"].mean()),
    }


def per_seed_summary(episodes: pd.DataFrame, group_cols=("experiment", "condition", "agent", "seed")) -> pd.DataFrame:
    """Per-seed metrics for every experiment condition."""
    cols = [c for c in group_cols if c in episodes.columns]
    rows = []
    for key, g in episodes.groupby(cols, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(cols, key)), **summarize_episodes(g)})
    return pd.DataFrame(rows)


def generalization_gap(seed_summary: pd.DataFrame, train_exp: str = "train_dist", test_exp: str = "E2_iid") -> pd.DataFrame:
    """G = R_train - R_test per (agent, seed), plus success-rate gap."""
    tr = seed_summary[seed_summary["experiment"] == train_exp].set_index(["agent", "seed"])
    te = seed_summary[seed_summary["experiment"] == test_exp].set_index(["agent", "seed"])
    idx = tr.index.intersection(te.index)
    out = pd.DataFrame({
        "R_train": tr.loc[idx, "mean_reward"],
        "R_test": te.loc[idx, "mean_reward"],
        "S_train": tr.loc[idx, "success_rate"],
        "S_test": te.loc[idx, "success_rate"],
    })
    out["gap_reward"] = out["R_train"] - out["R_test"]
    out["gap_success"] = out["S_train"] - out["S_test"]
    return out.reset_index()


def steps_to_threshold(curve: pd.DataFrame, threshold: float, col: str = "val_success_rate") -> float:
    hit = curve[curve[col] >= threshold]
    return float(hit["timestep"].iloc[0]) if len(hit) else float("nan")


def normalized_auc(curve: pd.DataFrame, col: str = "val_success_rate") -> float:
    """Trapezoidal area under the curve divided by the time span (in [0, 1])."""
    c = curve.sort_values("timestep")
    if len(c) < 2:
        return float("nan")
    x, y = c["timestep"].to_numpy(float), c[col].to_numpy(float)
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0) / (x[-1] - x[0]))


def convergence_step(curve: pd.DataFrame, col: str = "val_success_rate", frac: float = 0.9) -> float:
    """First timestep reaching ``frac`` of the run's final value (NaN if final <= 0)."""
    c = curve.sort_values("timestep")
    final = float(c[col].iloc[-1])
    if final <= 0:
        return float("nan")
    return steps_to_threshold(c, frac * final, col)


def sample_efficiency_table(curves: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Per (agent, seed) sample-efficiency metrics from validation curves."""
    rows = []
    for (agent, seed), c in curves.groupby(["agent", "seed"]):
        rows.append({
            "agent": agent, "seed": seed,
            "steps_to_threshold": steps_to_threshold(c, threshold),
            "threshold": threshold,
            "val_auc": normalized_auc(c),
            "convergence_step_90pct": convergence_step(c),
            "final_val_success": float(c.sort_values("timestep")["val_success_rate"].iloc[-1]),
        })
    return pd.DataFrame(rows)


def smooth_training_curve(episodes: pd.DataFrame, bin_size: int, total: Optional[int] = None) -> pd.DataFrame:
    """Bin training episodes by timestep for learning curves (per agent/seed)."""
    df = episodes.copy()
    df["bin"] = (df["timestep"] // bin_size + 1) * bin_size
    keys = [c for c in ("agent", "seed") if c in df.columns] + ["bin"]
    out = df.groupby(keys).agg(reward=("reward", "mean"), success=("success", "mean"),
                               length=("length", "mean"), n=("reward", "size")).reset_index()
    return out.rename(columns={"bin": "timestep"})
