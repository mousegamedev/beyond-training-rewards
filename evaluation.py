"""Reproducible evaluation of trained policies on fixed sets of maps.

Every agent is evaluated on exactly the same list of maps (loaded from the
experiment's ``test_sets`` directory) with the same environment settings. Each
map is played ``episodes_per_map`` times; with ``deterministic=True`` (default)
the greedy action is used and one episode per map is sufficient.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from environment import GridMap, GridWorldEnv, RewardConfig
from environment_generator import MapSetSource


def make_eval_env(maps: Sequence[GridMap], env_kwargs: dict[str, Any]) -> GridWorldEnv:
    return GridWorldEnv(MapSetSource(maps), **env_kwargs)


def run_episode(model, env: GridWorldEnv, grid: GridMap, deterministic: bool = True, seed: Optional[int] = None,
                record_trajectory: bool = False) -> dict[str, Any]:
    """Play one episode on ``grid``; returns per-episode metrics (and trajectory)."""
    obs, info = env.reset(seed=seed, options={"grid": grid})
    traj = [env.agent_pos]
    actions: list[int] = []
    total = 0.0
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        action = int(np.asarray(action).item())
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        done = terminated or truncated
        if record_trajectory:
            traj.append(env.agent_pos)
            actions.append(action)
    result = {
        "map_hash": grid.map_hash(),
        "height": grid.height,
        "width": grid.width,
        "density": round(grid.density, 4),
        "optimal_steps": info["optimal_steps"],
        "success": bool(info.get("is_success", False)),
        "timeout": bool(info.get("timeout", False)),
        "reward": float(total),
        "steps": int(info["steps"]),
        "collisions": int(info["collisions"]),
        "max_steps": env.max_steps,
    }
    if record_trajectory:
        result["trajectory"] = traj
        result["actions"] = actions
    return result


def evaluate_on_maps(
    model,
    maps: Sequence[GridMap],
    env_kwargs: dict[str, Any],
    deterministic: bool = True,
    episodes_per_map: int = 1,
    seed: int = 0,
) -> pd.DataFrame:
    """Evaluate ``model`` on every map; returns one row per episode."""
    env = make_eval_env(maps, env_kwargs)
    rows = []
    for i, grid in enumerate(maps):
        for ep in range(episodes_per_map):
            r = run_episode(model, env, grid, deterministic, seed=seed + i * episodes_per_map + ep)
            r["map_index"] = i
            r["episode"] = ep
            rows.append(r)
    df = pd.DataFrame(rows)
    # Path efficiency: optimal / actual steps for successful episodes, 0 for failures.
    df["path_efficiency"] = np.where(df["success"], df["optimal_steps"] / df["steps"].clip(lower=1), 0.0)
    return df


def rollout_trajectory(model, grid: GridMap, env_kwargs: dict[str, Any], deterministic: bool = True,
                       seed: int = 0) -> dict[str, Any]:
    """Single-episode rollout recording the agent's positions (for visualisation)."""
    env = make_eval_env([grid], env_kwargs)
    return run_episode(model, env, grid, deterministic, seed=seed, record_trajectory=True)


class RandomPolicy:
    """Uniform random baseline with the SB3 ``predict`` interface."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def predict(self, obs, deterministic: bool = True):
        return self.rng.integers(0, 4), None
