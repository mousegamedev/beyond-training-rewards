"""Procedural generation of solvable grid-world maps and data-split management.

Key guarantees
--------------
* Every generated map is **solvable**: a BFS path from start to target exists.
* Generation is **deterministic** given a seed (``numpy.random.Generator``).
* Held-out maps (validation and all test suites) are **disjoint** from training
  maps: training map sources receive the set of held-out map hashes and reject
  any candidate whose hash is in that set.
* Independent named random streams are derived from a single master seed with
  :func:`derive_seed`, so the training, validation and test generators never
  share a random stream.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from environment import GridMap, bfs_shortest_path


def derive_seed(master_seed: int, *names: object) -> int:
    """Derive an independent 32-bit seed from a master seed and a name path."""
    key = json.dumps([int(master_seed), *[str(n) for n in names]])
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


@dataclass
class GeneratorConfig:
    """Distribution of procedurally generated maps.

    Attributes
    ----------
    sizes: square grid side lengths sampled uniformly.
    density_range: obstacle density sampled uniformly in ``[lo, hi]``; the
        realised density is ``round(d * h * w) / (h * w)``.
    min_distance / max_distance: bounds on the BFS shortest-path length between
        start and target (``max_distance=None`` -> unbounded).
    randomize_start_goal: if ``False`` the start is the top-left and the target
        the bottom-right corner.
    """

    sizes: Sequence[int] = (10,)
    density_range: tuple[float, float] = (0.10, 0.30)
    min_distance: int = 2
    max_distance: Optional[int] = None
    randomize_start_goal: bool = True
    max_attempts: int = 5000

    def to_dict(self) -> dict:
        d = asdict(self)
        d["sizes"] = list(self.sizes)
        d["density_range"] = list(self.density_range)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "GeneratorConfig":
        d = dict(d)
        d["sizes"] = tuple(d.get("sizes", (10,)))
        d["density_range"] = tuple(d.get("density_range", (0.1, 0.3)))
        return cls(**d)


class MapGenerationError(RuntimeError):
    pass


class EnvironmentGenerator:
    """Samples solvable maps from a :class:`GeneratorConfig`."""

    def __init__(self, config: GeneratorConfig, excluded_hashes: Optional[Iterable[str]] = None) -> None:
        self.config = config
        self.excluded_hashes: set[str] = set(excluded_hashes or ())
        self.rejected_excluded = 0  # number of candidates rejected for overlapping held-out maps

    def generate(self, rng: np.random.Generator) -> GridMap:
        cfg = self.config
        lo, hi = cfg.density_range
        for _ in range(cfg.max_attempts):
            n = int(rng.choice(np.asarray(cfg.sizes)))
            h = w = n
            density = float(rng.uniform(lo, hi))
            n_cells = h * w
            if cfg.randomize_start_goal:
                s_idx, g_idx = rng.choice(n_cells, size=2, replace=False)
                start = (int(s_idx // w), int(s_idx % w))
                goal = (int(g_idx // w), int(g_idx % w))
            else:
                start, goal = (0, 0), (h - 1, w - 1)
            free_pool = [i for i in range(n_cells) if i not in (start[0] * w + start[1], goal[0] * w + goal[1])]
            n_obs = min(int(round(density * n_cells)), len(free_pool))
            obstacles = np.zeros(n_cells, dtype=bool)
            if n_obs > 0:
                obstacles[rng.choice(free_pool, size=n_obs, replace=False)] = True
            obstacles = obstacles.reshape(h, w)
            path = bfs_shortest_path(obstacles, start, goal)
            if path is None:
                continue
            dist = len(path) - 1
            if dist < cfg.min_distance or (cfg.max_distance is not None and dist > cfg.max_distance):
                continue
            grid = GridMap(obstacles, start, goal)
            if self.excluded_hashes and grid.map_hash() in self.excluded_hashes:
                self.rejected_excluded += 1
                continue
            return grid
        raise MapGenerationError(
            f"Could not generate a solvable map within {cfg.max_attempts} attempts for config {cfg}"
        )

    def generate_set(self, n: int, seed: int, unique: bool = True) -> list[GridMap]:
        """Generate ``n`` maps with a dedicated RNG; optionally all distinct."""
        rng = np.random.default_rng(seed)
        maps: list[GridMap] = []
        seen: set[str] = set()
        guard = 0
        while len(maps) < n:
            grid = self.generate(rng)
            h = grid.map_hash()
            guard += 1
            if guard > 50 * n + 1000:
                raise MapGenerationError("Could not produce enough unique maps")
            if unique and h in seen:
                continue
            seen.add(h)
            maps.append(grid)
        return maps


# ---------------------------------------------------------------- map sources
class FixedMapSource:
    """Always returns the same map (Agent A)."""

    def __init__(self, grid: GridMap) -> None:
        self.grid = grid

    def sample(self, rng: np.random.Generator) -> GridMap:
        return self.grid


class ProceduralMapSource:
    """Generates a new valid map at every episode (Agent B)."""

    def __init__(self, generator: EnvironmentGenerator) -> None:
        self.generator = generator

    def sample(self, rng: np.random.Generator) -> GridMap:
        return self.generator.generate(rng)


class MapSetSource:
    """Cycles through a fixed list of maps (used for evaluation)."""

    def __init__(self, maps: Sequence[GridMap]) -> None:
        self.maps = list(maps)
        self.idx = 0

    def sample(self, rng: np.random.Generator) -> GridMap:
        grid = self.maps[self.idx % len(self.maps)]
        self.idx += 1
        return grid


# ---------------------------------------------------------- persistence utils
def save_maps(maps: Sequence[GridMap], path: str | Path, meta: Optional[dict] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta or {}, "maps": [m.to_dict() for m in maps]}
    path.write_text(json.dumps(payload))


def load_maps(path: str | Path) -> tuple[list[GridMap], dict]:
    payload = json.loads(Path(path).read_text())
    return [GridMap.from_dict(d) for d in payload["maps"]], payload.get("meta", {})


def hashes_of(maps: Iterable[GridMap]) -> set[str]:
    return {m.map_hash() for m in maps}
