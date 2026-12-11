"""Grid-world navigation environment (Gymnasium API).

The environment places an agent on a rectangular grid containing obstacles. The
agent must reach a target cell using four discrete actions (up, down, left,
right). Maps are supplied by a *map source* (see ``environment_generator.py``),
which makes the same environment class usable for a fixed map (Agent A),
procedurally randomized maps (Agent B) and curriculum-controlled maps (Agent C).

Reward function (documented defaults, see ``RewardConfig``)
-----------------------------------------------------------
* ``+1.00``  reaching the target (episode terminates)
* ``-0.01``  every step (time penalty)
* ``-0.05``  additional penalty for attempting to move into an obstacle or the
  grid boundary (the agent stays in place)
* ``-0.50``  additional penalty when the episode exceeds the maximum length
  (episode is truncated)

Observation architectures
-------------------------
Both modes produce a fixed-shape tensor so that a single policy network can be
evaluated on maps of different sizes, **up to** ``max_grid_size``. Maps larger
than ``max_grid_size`` are not supported by the architecture and raise an error.

* ``"egocentric"`` (default): a ``(3, 2S-1, 2S-1)`` window centred on the agent,
  with ``S = max_grid_size``. Channels: obstacle-or-outside, target, inside-grid.
  Because the window covers the whole map from any position of any map of size
  ``<= S``, the policy is fully observed, and the input is translation invariant.
* ``"global"``: a ``(4, S, S)`` canvas with the map anchored to the top-left.
  Channels: obstacle-or-outside, agent, target, inside-grid.
"""
from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Optional, Protocol

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# (d_row, d_col); row 0 is the top of the grid.
ACTION_DELTAS: dict[int, tuple[int, int]] = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
ACTION_NAMES = ["up", "down", "left", "right"]
OBS_MODES = ("egocentric", "global")


@dataclass(frozen=True)
class RewardConfig:
    """Reward values. Kept identical for every agent and every evaluation."""

    goal: float = 1.0
    step: float = -0.01
    collision: float = -0.05
    timeout: float = -0.5

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


Position = tuple[int, int]


def bfs_shortest_path(obstacles: np.ndarray, start: Position, goal: Position) -> Optional[list[Position]]:
    """Breadth-first search on a 4-connected grid.

    Returns the list of cells from ``start`` to ``goal`` (inclusive), or ``None``
    if the goal is unreachable.
    """
    h, w = obstacles.shape
    if obstacles[start] or obstacles[goal]:
        return None
    parent: dict[Position, Optional[Position]] = {start: None}
    queue: deque[Position] = deque([start])
    while queue:
        cell = queue.popleft()
        if cell == goal:
            path = [cell]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])  # type: ignore[arg-type]
            return path[::-1]
        r, c = cell
        for dr, dc in ACTION_DELTAS.values():
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not obstacles[nr, nc] and (nr, nc) not in parent:
                parent[(nr, nc)] = cell
                queue.append((nr, nc))
    return None


@dataclass
class GridMap:
    """A single grid-world layout: obstacle mask, start cell and target cell."""

    obstacles: np.ndarray  # bool array of shape (height, width)
    start: Position
    goal: Position

    def __post_init__(self) -> None:
        self.obstacles = np.asarray(self.obstacles, dtype=bool)
        self.start = (int(self.start[0]), int(self.start[1]))
        self.goal = (int(self.goal[0]), int(self.goal[1]))

    @property
    def height(self) -> int:
        return int(self.obstacles.shape[0])

    @property
    def width(self) -> int:
        return int(self.obstacles.shape[1])

    @property
    def density(self) -> float:
        return float(self.obstacles.mean())

    def map_hash(self) -> str:
        """Content hash used to guarantee disjoint train / validation / test maps."""
        h = hashlib.sha1()
        h.update(np.array(self.obstacles.shape, dtype=np.int64).tobytes())
        h.update(np.packbits(self.obstacles).tobytes())
        h.update(np.array([*self.start, *self.goal], dtype=np.int64).tobytes())
        return h.hexdigest()[:16]

    def shortest_path(self) -> Optional[list[Position]]:
        return bfs_shortest_path(self.obstacles, self.start, self.goal)

    def optimal_steps(self) -> int:
        """Number of actions on the shortest path (-1 if unsolvable)."""
        path = self.shortest_path()
        return -1 if path is None else len(path) - 1

    def is_solvable(self) -> bool:
        return self.shortest_path() is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "height": self.height,
            "width": self.width,
            "obstacles": [[int(v) for v in row] for row in self.obstacles],
            "start": list(self.start),
            "goal": list(self.goal),
            "hash": self.map_hash(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GridMap":
        return cls(np.array(d["obstacles"], dtype=bool), tuple(d["start"]), tuple(d["goal"]))


class MapSource(Protocol):
    """Anything that can provide a map at the beginning of an episode."""

    def sample(self, rng: np.random.Generator) -> GridMap: ...


class GridWorldEnv(gym.Env):
    """Gymnasium grid-world navigation environment.

    Parameters
    ----------
    map_source:
        Object with ``sample(rng) -> GridMap``; called at every ``reset``.
    max_grid_size:
        Largest map side supported by the observation (``S``).
    obs_mode:
        ``"egocentric"`` or ``"global"`` (see module docstring).
    max_steps:
        Fixed episode limit. If ``None``, ``max_steps_multiplier * (h + w)``.
    """

    metadata = {"render_modes": ["ansi", "rgb_array"], "render_fps": 4}

    def __init__(
        self,
        map_source: MapSource,
        max_grid_size: int = 12,
        obs_mode: str = "egocentric",
        reward_config: RewardConfig | None = None,
        max_steps: Optional[int] = None,
        max_steps_multiplier: float = 4.0,
        record_map_hashes: bool = False,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        if obs_mode not in OBS_MODES:
            raise ValueError(f"obs_mode must be one of {OBS_MODES}")
        self.map_source = map_source
        self.max_grid_size = int(max_grid_size)
        self.obs_mode = obs_mode
        self.rewards = reward_config or RewardConfig()
        self.fixed_max_steps = max_steps
        self.max_steps_multiplier = max_steps_multiplier
        self.render_mode = render_mode
        self.record_map_hashes = record_map_hashes
        self.seen_map_hashes: set[str] = set()

        S = self.max_grid_size
        if obs_mode == "egocentric":
            shape = (3, 2 * S - 1, 2 * S - 1)
        else:
            shape = (4, S, S)
        self.observation_space = spaces.Box(0.0, 1.0, shape=shape, dtype=np.float32)
        self.action_space = spaces.Discrete(4)

        self.grid: Optional[GridMap] = None
        self.agent_pos: Position = (0, 0)
        self.steps = 0
        self.collisions = 0
        self.total_reward = 0.0
        self.max_steps = 0
        self._optimal_steps = -1

    # ------------------------------------------------------------------ helpers
    def _check_supported(self, grid: GridMap) -> None:
        if grid.height > self.max_grid_size or grid.width > self.max_grid_size:
            raise ValueError(
                f"Map of size {grid.height}x{grid.width} exceeds max_grid_size={self.max_grid_size}; "
                "the observation architecture cannot represent it."
            )

    def _get_obs(self) -> np.ndarray:
        assert self.grid is not None
        g = self.grid
        S = self.max_grid_size
        h, w = g.height, g.width
        if self.obs_mode == "global":
            obs = np.zeros((4, S, S), dtype=np.float32)
            obs[0] = 1.0
            obs[0, :h, :w] = g.obstacles
            obs[1, self.agent_pos[0], self.agent_pos[1]] = 1.0
            obs[2, g.goal[0], g.goal[1]] = 1.0
            obs[3, :h, :w] = 1.0
            return obs
        C = 2 * S - 1
        obs = np.zeros((3, C, C), dtype=np.float32)
        obs[0] = 1.0
        # map cell (r, c) -> window cell (r - ar + S - 1, c - ac + S - 1)
        r0 = S - 1 - self.agent_pos[0]
        c0 = S - 1 - self.agent_pos[1]
        obs[0, r0:r0 + h, c0:c0 + w] = g.obstacles
        obs[1, g.goal[0] + r0, g.goal[1] + c0] = 1.0
        obs[2, r0:r0 + h, c0:c0 + w] = 1.0
        return obs

    def _info(self) -> dict[str, Any]:
        assert self.grid is not None
        return {
            "agent_pos": self.agent_pos,
            "steps": self.steps,
            "collisions": self.collisions,
            "optimal_steps": self._optimal_steps,
            "map_hash": self._map_hash,
            "density": self.grid.density,
            "grid_size": (self.grid.height, self.grid.width),
        }

    # --------------------------------------------------------------- gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = options or {}
        grid = options.get("grid") or self.map_source.sample(self.np_random)
        self._check_supported(grid)
        self.grid = grid
        self.agent_pos = grid.start
        self.steps = 0
        self.collisions = 0
        self.total_reward = 0.0
        self._map_hash = grid.map_hash()
        self._optimal_steps = grid.optimal_steps()
        if self.record_map_hashes:
            self.seen_map_hashes.add(self._map_hash)
        h, w = grid.height, grid.width
        self.max_steps = int(self.fixed_max_steps or round(self.max_steps_multiplier * (h + w)))
        return self._get_obs(), self._info()

    def step(self, action: int):
        assert self.grid is not None, "call reset() first"
        action = int(action)
        if action not in ACTION_DELTAS:
            raise ValueError(f"invalid action {action}")
        dr, dc = ACTION_DELTAS[action]
        r, c = self.agent_pos
        nr, nc = r + dr, c + dc
        reward = self.rewards.step
        inside = 0 <= nr < self.grid.height and 0 <= nc < self.grid.width
        if inside and not self.grid.obstacles[nr, nc]:
            self.agent_pos = (nr, nc)
        else:
            reward += self.rewards.collision
            self.collisions += 1
        self.steps += 1

        terminated = self.agent_pos == self.grid.goal
        truncated = False
        if terminated:
            reward += self.rewards.goal
        elif self.steps >= self.max_steps:
            truncated = True
            reward += self.rewards.timeout
        self.total_reward += reward

        info = self._info()
        if terminated or truncated:
            info["is_success"] = bool(terminated)
            info["timeout"] = bool(truncated)
            info["episode_reward"] = self.total_reward
        return self._get_obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------ curriculum
    def set_curriculum_level(self, level: int) -> None:
        if hasattr(self.map_source, "set_level"):
            self.map_source.set_level(level)  # type: ignore[attr-defined]

    def get_seen_map_hashes(self) -> set[str]:
        return set(self.seen_map_hashes)

    # ------------------------------------------------------------- rendering
    def render(self):
        if self.grid is None:
            return None
        if self.render_mode == "rgb_array":
            return render_rgb(self.grid, self.agent_pos)
        return render_ansi(self.grid, self.agent_pos)


def render_ansi(grid: GridMap, agent_pos: Optional[Position] = None) -> str:
    rows = []
    for r in range(grid.height):
        line = []
        for c in range(grid.width):
            if agent_pos is not None and (r, c) == agent_pos:
                line.append("A")
            elif (r, c) == grid.goal:
                line.append("G")
            elif (r, c) == grid.start:
                line.append("S")
            elif grid.obstacles[r, c]:
                line.append("#")
            else:
                line.append(".")
        rows.append(" ".join(line))
    return "\n".join(rows)


def render_rgb(grid: GridMap, agent_pos: Optional[Position] = None, cell: int = 16) -> np.ndarray:
    img = np.full((grid.height, grid.width, 3), 255, dtype=np.uint8)
    img[grid.obstacles] = (60, 60, 60)
    img[grid.start] = (37, 125, 224)
    img[grid.goal] = (0, 138, 23)
    if agent_pos is not None:
        img[agent_pos] = (236, 70, 71)
    return np.kron(img, np.ones((cell, cell, 1), dtype=np.uint8))
