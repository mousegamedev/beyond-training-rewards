"""Curriculum-based environment randomization (Agent C).

The curriculum is a list of :class:`CurriculumLevel` objects ordered from easy to
hard. The **final level is identical to Agent B's training distribution**, so
Agents B and C are ultimately trained on the same map distribution; they differ
only in the order in which difficulty is presented.

Progression rules (explicit and logged)
---------------------------------------
The level advances from ``k`` to ``k + 1`` when either rule fires:

1. **Performance rule** – at least ``min_episodes_per_level`` episodes were
   completed at level ``k`` *and* the success rate over the last ``window``
   episodes at level ``k`` is ``>= success_threshold``.
2. **Budget rule** – the number of environment steps reached
   ``forced_advance_fractions[k] * total_timesteps``. This guarantees the agent
   reaches the target distribution with a known minimum share of the budget,
   independent of learning speed.

Every advancement is recorded as an event with the timestep, the rule that fired
and the rolling success rate at that moment.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from environment import GridMap
from environment_generator import EnvironmentGenerator, GeneratorConfig


@dataclass
class CurriculumLevel:
    name: str
    density_range: tuple[float, float]
    min_distance: int = 2
    max_distance: Optional[int] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["density_range"] = list(self.density_range)
        return d


def default_levels(final: GeneratorConfig) -> list[CurriculumLevel]:
    """Four levels ending exactly at the procedural (Agent B) distribution."""
    lo, hi = final.density_range
    return [
        CurriculumLevel("L0-empty-short", (0.0, min(0.05, lo)), 1, 6),
        CurriculumLevel("L1-sparse", (min(0.05, lo), max(lo, 0.12)), 2, 10),
        CurriculumLevel("L2-medium", (lo, (lo + hi) / 2), 2, None),
        CurriculumLevel("L3-target", (lo, hi), final.min_distance, final.max_distance),
    ]


@dataclass
class CurriculumConfig:
    levels: list[CurriculumLevel] = field(default_factory=list)
    window: int = 100
    success_threshold: float = 0.8
    min_episodes_per_level: int = 200
    # Fraction of the total budget at which level k -> k+1 is forced (len = n_levels - 1).
    forced_advance_fractions: Optional[list[float]] = field(default_factory=lambda: [0.15, 0.30, 0.45])

    def to_dict(self) -> dict:
        return {
            "levels": [lv.to_dict() for lv in self.levels],
            "window": self.window,
            "success_threshold": self.success_threshold,
            "min_episodes_per_level": self.min_episodes_per_level,
            "forced_advance_fractions": self.forced_advance_fractions,
        }

    @classmethod
    def from_dict(cls, d: dict, final: GeneratorConfig) -> "CurriculumConfig":
        levels = [
            CurriculumLevel(lv["name"], tuple(lv["density_range"]), lv.get("min_distance", 2), lv.get("max_distance"))
            for lv in d.get("levels", [])
        ] or default_levels(final)
        return cls(
            levels=levels,
            window=d.get("window", 100),
            success_threshold=d.get("success_threshold", 0.8),
            min_episodes_per_level=d.get("min_episodes_per_level", 200),
            forced_advance_fractions=d.get("forced_advance_fractions", [0.15, 0.30, 0.45]),
        )


class CurriculumMapSource:
    """Map source whose difficulty is set externally by the scheduler."""

    def __init__(self, levels: Sequence[CurriculumLevel], base: GeneratorConfig, excluded_hashes=None) -> None:
        self.levels = list(levels)
        self.generators = []
        for lv in self.levels:
            cfg = GeneratorConfig(
                sizes=base.sizes,
                density_range=tuple(lv.density_range),
                min_distance=lv.min_distance,
                max_distance=lv.max_distance,
                randomize_start_goal=base.randomize_start_goal,
                max_attempts=base.max_attempts,
            )
            self.generators.append(EnvironmentGenerator(cfg, excluded_hashes))
        self.level = 0

    def set_level(self, level: int) -> None:
        self.level = int(np.clip(level, 0, len(self.levels) - 1))

    def sample(self, rng: np.random.Generator) -> GridMap:
        return self.generators[self.level].generate(rng)


class CurriculumScheduler:
    """Implements the progression rules and records every level change."""

    def __init__(self, config: CurriculumConfig, total_timesteps: int) -> None:
        self.config = config
        self.total_timesteps = int(total_timesteps)
        self.level = 0
        self.recent: deque[float] = deque(maxlen=config.window)
        self.episodes_at_level = 0
        self.events: list[dict] = [
            {"timestep": 0, "from_level": None, "to_level": 0, "level_name": config.levels[0].name,
             "reason": "initial", "rolling_success": float("nan"), "episodes_at_level": 0}
        ]

    @property
    def n_levels(self) -> int:
        return len(self.config.levels)

    def rolling_success(self) -> float:
        return float(np.mean(self.recent)) if self.recent else float("nan")

    def record_episode(self, success: bool) -> None:
        self.recent.append(float(success))
        self.episodes_at_level += 1

    def check_advance(self, timestep: int) -> Optional[dict]:
        """Return an event dict if the level should advance now, else ``None``."""
        if self.level >= self.n_levels - 1:
            return None
        cfg = self.config
        reason = None
        if (
            self.episodes_at_level >= cfg.min_episodes_per_level
            and len(self.recent) >= cfg.window
            and self.rolling_success() >= cfg.success_threshold
        ):
            reason = (f"performance: rolling success {self.rolling_success():.3f} >= {cfg.success_threshold} "
                      f"over last {cfg.window} episodes")
        elif cfg.forced_advance_fractions and self.level < len(cfg.forced_advance_fractions):
            limit = cfg.forced_advance_fractions[self.level] * self.total_timesteps
            if timestep >= limit:
                reason = f"budget: reached {cfg.forced_advance_fractions[self.level]:.0%} of training budget"
        if reason is None:
            return None
        event = {
            "timestep": int(timestep),
            "from_level": self.level,
            "to_level": self.level + 1,
            "level_name": cfg.levels[self.level + 1].name,
            "reason": reason,
            "rolling_success": self.rolling_success(),
            "episodes_at_level": self.episodes_at_level,
        }
        self.level += 1
        self.recent.clear()
        self.episodes_at_level = 0
        self.events.append(event)
        return event


class CurriculumCallback(BaseCallback):
    """SB3 callback that feeds episode outcomes to the scheduler and updates envs."""

    def __init__(self, scheduler: CurriculumScheduler, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.scheduler = scheduler

    def _on_training_start(self) -> None:
        self.training_env.env_method("set_curriculum_level", self.scheduler.level)

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.scheduler.record_episode(bool(info.get("is_success", False)))
        event = self.scheduler.check_advance(self.num_timesteps)
        if event is not None:
            self.training_env.env_method("set_curriculum_level", self.scheduler.level)
            if self.verbose:
                print(f"[curriculum] t={event['timestep']}: level {event['from_level']} -> {event['to_level']} ({event['reason']})")
        self.logger.record("curriculum/level", self.scheduler.level)
        return True
