import numpy as np

from curriculum import CurriculumConfig, CurriculumMapSource, CurriculumScheduler, default_levels
from environment_generator import GeneratorConfig


def cfg(**kw):
    base = GeneratorConfig()
    return CurriculumConfig(levels=default_levels(base), window=10, success_threshold=0.8,
                            min_episodes_per_level=10, **kw)


def test_final_level_matches_training_distribution():
    base = GeneratorConfig(density_range=(0.1, 0.3))
    assert tuple(default_levels(base)[-1].density_range) == (0.1, 0.3)


def test_performance_rule_advances():
    s = CurriculumScheduler(cfg(forced_advance_fractions=None), total_timesteps=10_000)
    for _ in range(9):
        s.record_episode(True)
    assert s.check_advance(100) is None  # not enough episodes yet
    s.record_episode(True)
    ev = s.check_advance(110)
    assert ev and ev["to_level"] == 1 and ev["reason"].startswith("performance")
    assert s.episodes_at_level == 0


def test_no_advance_when_success_low():
    s = CurriculumScheduler(cfg(forced_advance_fractions=None), total_timesteps=10_000)
    for i in range(50):
        s.record_episode(i % 2 == 0)
    assert s.check_advance(1000) is None


def test_budget_rule_and_last_level():
    s = CurriculumScheduler(cfg(forced_advance_fractions=[0.1, 0.2, 0.3]), total_timesteps=1000)
    assert s.check_advance(50) is None
    assert s.check_advance(100)["reason"].startswith("budget")
    assert s.check_advance(200)["to_level"] == 2
    assert s.check_advance(300)["to_level"] == 3
    assert s.check_advance(10_000) is None  # already at the final level
    assert [e["to_level"] for e in s.events] == [0, 1, 2, 3]


def test_map_source_difficulty_increases():
    base = GeneratorConfig()
    src = CurriculumMapSource(default_levels(base), base)
    rng = np.random.default_rng(0)
    easy = np.mean([src.sample(rng).density for _ in range(50)])
    src.set_level(3)
    hard = np.mean([src.sample(rng).density for _ in range(50)])
    assert easy < hard
