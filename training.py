"""Training of a single PPO run (one agent type, one seed).

Outputs written to ``run_dir``:

* ``model_final.zip``            – policy after the full interaction budget
* ``model_best_val.zip``         – policy with the best validation success rate
* ``checkpoints/``               – periodic checkpoints
* ``training_episodes.csv``      – every completed training episode (reward, length, success, level)
* ``validation_curve.csv``       – periodic greedy evaluation on the validation set
* ``curriculum_events.csv``      – level changes and the rule that triggered them (Agent C)
* ``train_map_hashes.txt``       – hashes of every map seen during training
* ``run_summary.json``           – metadata and integrity checks
* ``tensorboard/``               – TensorBoard logs
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import torch
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from agents import PPOHyperparameters, build_ppo, make_map_source
from curriculum import CurriculumCallback, CurriculumConfig, CurriculumScheduler
from environment import GridMap, GridWorldEnv
from environment_generator import GeneratorConfig
from evaluation import evaluate_on_maps

ProgressFn = Callable[[dict[str, Any]], None]


@dataclass
class RunConfig:
    agent_type: str
    seed: int
    total_timesteps: int
    hyperparameters: PPOHyperparameters
    train_generator: GeneratorConfig
    env_kwargs: dict[str, Any]
    validation_maps: list[GridMap]
    excluded_hashes: set[str]
    fixed_map: Optional[GridMap] = None
    curriculum: Optional[CurriculumConfig] = None
    eval_freq: int = 10_000
    checkpoint_freq: int = 50_000
    torch_threads: int = 1
    verbose: int = 0


class EpisodeLogger(BaseCallback):
    """Records every completed training episode."""

    def __init__(self, scheduler: Optional[CurriculumScheduler] = None) -> None:
        super().__init__()
        self.rows: list[dict[str, Any]] = []
        self.scheduler = scheduler

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.rows.append({
                    "timestep": self.num_timesteps,
                    "reward": float(info.get("episode_reward", np.nan)),
                    "length": int(info.get("steps", 0)),
                    "success": bool(info.get("is_success", False)),
                    "optimal_steps": int(info.get("optimal_steps", -1)),
                    "density": float(info.get("density", np.nan)),
                    "curriculum_level": self.scheduler.level if self.scheduler else np.nan,
                })
        if self.rows:
            recent = self.rows[-100:]
            self.logger.record("train/success_rate_100", float(np.mean([r["success"] for r in recent])))
        return True


class ValidationCallback(BaseCallback):
    """Greedy evaluation on the fixed validation set every ``eval_freq`` steps."""

    def __init__(self, maps: list[GridMap], env_kwargs: dict, eval_freq: int, best_path: Path,
                 progress_fn: Optional[ProgressFn] = None, total_timesteps: int = 0) -> None:
        super().__init__()
        self.maps = maps
        self.env_kwargs = env_kwargs
        self.eval_freq = eval_freq
        self.best_path = best_path
        self.progress_fn = progress_fn
        self.total = total_timesteps
        self.rows: list[dict[str, Any]] = []
        self.best = -1.0
        self._next = 0

    def _evaluate(self) -> None:
        df = evaluate_on_maps(self.model, self.maps, self.env_kwargs, deterministic=True)
        row = {
            "timestep": self.num_timesteps,
            "val_success_rate": float(df["success"].mean()),
            "val_mean_reward": float(df["reward"].mean()),
            "val_mean_steps": float(df["steps"].mean()),
            "val_path_efficiency": float(df["path_efficiency"].mean()),
            "wall_time_s": time.time(),
        }
        self.rows.append(row)
        for k in ("val_success_rate", "val_mean_reward", "val_mean_steps"):
            self.logger.record(f"validation/{k}", row[k])
        if row["val_success_rate"] > self.best:
            self.best = row["val_success_rate"]
            self.model.save(self.best_path)
        if self.progress_fn:
            self.progress_fn({"timestep": self.num_timesteps, "total": self.total, **row})

    def _on_training_start(self) -> None:
        self._evaluate()
        self._next = self.eval_freq

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next:
            self._evaluate()
            self._next += self.eval_freq
        return True


class ProgressCallback(BaseCallback):
    """Lightweight progress reporting for UIs."""

    def __init__(self, fn: ProgressFn, total: int, every: int = 2048) -> None:
        super().__init__()
        self.fn, self.total, self.every, self._last = fn, total, every, 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last >= self.every:
            self._last = self.num_timesteps
            self.fn({"timestep": self.num_timesteps, "total": self.total})
        return True


def make_train_env(cfg: RunConfig, curriculum_needed: bool) -> VecMonitor:
    def factory(i: int):
        def _init():
            source = make_map_source(cfg.agent_type, cfg.train_generator, cfg.fixed_map, cfg.excluded_hashes,
                                     cfg.curriculum if curriculum_needed else None)
            return GridWorldEnv(source, record_map_hashes=True, **cfg.env_kwargs)
        return _init
    return VecMonitor(DummyVecEnv([factory(i) for i in range(cfg.hyperparameters.n_envs)]),
                      info_keywords=("is_success",))


def train_agent(cfg: RunConfig, run_dir: str | Path, progress_fn: Optional[ProgressFn] = None) -> dict[str, Any]:
    """Train one PPO run and write all artifacts to ``run_dir``. Returns the run summary."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, cfg.torch_threads))
    set_random_seed(cfg.seed)

    is_curriculum = cfg.agent_type == "C"
    env = make_train_env(cfg, is_curriculum)
    model = build_ppo(env, cfg.hyperparameters, cfg.seed, tensorboard_log=str(run_dir / "tensorboard"),
                      verbose=cfg.verbose)

    scheduler = CurriculumScheduler(cfg.curriculum, cfg.total_timesteps) if is_curriculum else None
    episode_logger = EpisodeLogger(scheduler)
    validation = ValidationCallback(cfg.validation_maps, cfg.env_kwargs, cfg.eval_freq,
                                    run_dir / "model_best_val", progress_fn, cfg.total_timesteps)
    callbacks: list[BaseCallback] = [episode_logger, validation,
                                     CheckpointCallback(max(cfg.checkpoint_freq // cfg.hyperparameters.n_envs, 1),
                                                        str(run_dir / "checkpoints"), name_prefix="ppo")]
    if scheduler is not None:
        callbacks.insert(0, CurriculumCallback(scheduler, verbose=cfg.verbose))
    if progress_fn is not None:
        callbacks.append(ProgressCallback(progress_fn, cfg.total_timesteps))

    t0 = time.time()
    model.learn(total_timesteps=cfg.total_timesteps, callback=CallbackList(callbacks),
                tb_log_name=f"{cfg.agent_type}_seed{cfg.seed}", progress_bar=False)
    wall = time.time() - t0
    # Final validation point at the end of the budget (if not just evaluated).
    if not validation.rows or validation.rows[-1]["timestep"] != model.num_timesteps:
        validation._evaluate()
    model.save(run_dir / "model_final")

    pd.DataFrame(episode_logger.rows).to_csv(run_dir / "training_episodes.csv", index=False)
    pd.DataFrame(validation.rows).to_csv(run_dir / "validation_curve.csv", index=False)
    if scheduler is not None:
        pd.DataFrame(scheduler.events).to_csv(run_dir / "curriculum_events.csv", index=False)

    seen: set[str] = set()
    for s in env.env_method("get_seen_map_hashes"):
        seen |= s
    (run_dir / "train_map_hashes.txt").write_text("\n".join(sorted(seen)))
    overlap = len(seen & cfg.excluded_hashes)
    env.close()

    summary = {
        "agent_type": cfg.agent_type,
        "seed": cfg.seed,
        "requested_timesteps": cfg.total_timesteps,
        "actual_timesteps": int(model.num_timesteps),
        "wall_time_s": round(wall, 2),
        "n_training_episodes": len(episode_logger.rows),
        "n_unique_training_maps": len(seen),
        "heldout_overlap_count": overlap,
        "best_val_success_rate": validation.best,
        "final_val_success_rate": validation.rows[-1]["val_success_rate"],
        "final_curriculum_level": scheduler.level if scheduler else None,
        "hyperparameters": cfg.hyperparameters.to_dict(),
        "fixed_map_hash": cfg.fixed_map.map_hash() if cfg.fixed_map is not None and cfg.agent_type == "A" else None,
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    if overlap:
        raise RuntimeError(f"Integrity violation: {overlap} training maps overlap held-out maps")
    return summary
