"""Agent definitions: shared PPO hyper-parameters, policy network and map sources.

All three agents use *the same* PPO implementation (Stable-Baselines3), the same
network architecture and the same hyper-parameters. They differ only in the map
source used during training:

* **A – fixed**: one fixed map for the entire run.
* **B – procedural**: a new solvable map, sampled from the training
  distribution, at every episode.
* **C – curriculum**: procedurally generated maps whose difficulty increases
  according to explicit progression rules (see ``curriculum.py``). The final
  curriculum level equals Agent B's distribution.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from curriculum import CurriculumConfig, CurriculumMapSource
from environment import GridMap
from environment_generator import EnvironmentGenerator, FixedMapSource, GeneratorConfig, ProceduralMapSource

AGENT_TYPES = ("A", "B", "C")
AGENT_LABELS = {
    "A": "Agent A – Fixed map",
    "B": "Agent B – Procedural randomization",
    "C": "Agent C – Curriculum randomization",
}
AGENT_DESCRIPTIONS = {
    "A": "PPO trained on a single fixed grid-world layout (start, target and obstacles never change).",
    "B": "PPO trained on a freshly generated solvable map at every episode, sampled from the training distribution.",
    "C": "PPO trained on procedurally generated maps whose obstacle density and path length increase via an explicit curriculum; the final level equals Agent B's distribution.",
}
# Validated categorical palette (slots 1-3), see visualization.py.
AGENT_COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}


@dataclass
class PPOHyperparameters:
    """PPO settings shared by every agent (documented in every run's config)."""

    learning_rate: float = 3e-4
    n_steps: int = 256  # per environment -> rollout = n_steps * n_envs
    batch_size: int = 256
    n_epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    n_envs: int = 8
    features_dim: int = 128
    net_arch: list[int] = field(default_factory=lambda: [64])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PPOHyperparameters":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


class GridCNN(BaseFeaturesExtractor):
    """Small convolutional encoder suitable for 3- or 4-channel grid observations.

    Architecture: Conv(3x3,32,s1) -> Conv(3x3,64,s2) -> Conv(3x3,64,s2) -> Linear.
    The input shape is fixed by ``max_grid_size``; maps of any size up to that
    bound are representable (see ``environment.py``).
    """

    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 128) -> None:
        super().__init__(observation_space, features_dim)
        c = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(c, 32, 3, stride=1, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, *observation_space.shape)).shape[1]
        self.linear = nn.Sequential(nn.Linear(n_flat, features_dim), nn.ReLU())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(obs))


def make_map_source(
    agent_type: str,
    train_generator_config: GeneratorConfig,
    fixed_map: Optional[GridMap],
    excluded_hashes: set[str],
    curriculum_config: Optional[CurriculumConfig] = None,
):
    """Return the training map source for an agent type."""
    if agent_type == "A":
        if fixed_map is None:
            raise ValueError("Agent A requires a fixed map")
        return FixedMapSource(fixed_map)
    if agent_type == "B":
        return ProceduralMapSource(EnvironmentGenerator(train_generator_config, excluded_hashes))
    if agent_type == "C":
        if curriculum_config is None:
            raise ValueError("Agent C requires a curriculum configuration")
        return CurriculumMapSource(curriculum_config.levels, train_generator_config, excluded_hashes)
    raise ValueError(f"Unknown agent type {agent_type!r}; expected one of {AGENT_TYPES}")


def build_ppo(env, hp: PPOHyperparameters, seed: int, tensorboard_log: Optional[str] = None, verbose: int = 0) -> PPO:
    """Construct a PPO model with the shared architecture and hyper-parameters."""
    policy_kwargs = dict(
        features_extractor_class=GridCNN,
        features_extractor_kwargs=dict(features_dim=hp.features_dim),
        net_arch=dict(pi=list(hp.net_arch), vf=list(hp.net_arch)),
    )
    return PPO(
        "CnnPolicy",
        env,
        learning_rate=hp.learning_rate,
        n_steps=hp.n_steps,
        batch_size=hp.batch_size,
        n_epochs=hp.n_epochs,
        gamma=hp.gamma,
        gae_lambda=hp.gae_lambda,
        clip_range=hp.clip_range,
        ent_coef=hp.ent_coef,
        vf_coef=hp.vf_coef,
        max_grad_norm=hp.max_grad_norm,
        policy_kwargs=policy_kwargs,
        tensorboard_log=tensorboard_log,
        seed=seed,
        device="cpu",
        verbose=verbose,
    )
