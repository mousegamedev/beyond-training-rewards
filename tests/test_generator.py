import numpy as np
import pytest

from environment_generator import EnvironmentGenerator, GeneratorConfig, derive_seed, hashes_of, load_maps, save_maps


def test_generated_maps_are_solvable_and_in_range():
    gen = EnvironmentGenerator(GeneratorConfig(sizes=(8, 10), density_range=(0.2, 0.4), min_distance=3))
    maps = gen.generate_set(100, seed=1)
    for m in maps:
        assert m.is_solvable()
        assert m.optimal_steps() >= 3
        assert m.height in (8, 10)
        assert 0.15 <= m.density <= 0.45
        assert not m.obstacles[m.start] and not m.obstacles[m.goal]


def test_generation_is_deterministic():
    gen = EnvironmentGenerator(GeneratorConfig())
    a = [m.map_hash() for m in gen.generate_set(20, seed=5)]
    b = [m.map_hash() for m in gen.generate_set(20, seed=5)]
    c = [m.map_hash() for m in gen.generate_set(20, seed=6)]
    assert a == b and a != c


def test_excluded_hashes_are_never_generated():
    cfg = GeneratorConfig(sizes=(4,), density_range=(0.0, 0.0), min_distance=1)
    held = EnvironmentGenerator(cfg).generate_set(30, seed=0)
    excluded = hashes_of(held)
    gen = EnvironmentGenerator(cfg, excluded_hashes=excluded)
    rng = np.random.default_rng(0)
    out = [gen.generate(rng) for _ in range(300)]
    assert not (hashes_of(out) & excluded)
    assert gen.rejected_excluded > 0  # small map space: overlap candidates were actually rejected


def test_derive_seed_independent_streams():
    assert derive_seed(1, "a") == derive_seed(1, "a")
    assert derive_seed(1, "a") != derive_seed(1, "b") != derive_seed(2, "a")


def test_save_load_roundtrip(tmp_path):
    maps = EnvironmentGenerator(GeneratorConfig()).generate_set(5, seed=0)
    save_maps(maps, tmp_path / "m.json", {"k": 1})
    loaded, meta = load_maps(tmp_path / "m.json")
    assert [m.map_hash() for m in loaded] == [m.map_hash() for m in maps] and meta == {"k": 1}


def test_fixed_start_goal_option():
    m = EnvironmentGenerator(GeneratorConfig(randomize_start_goal=False)).generate(np.random.default_rng(0))
    assert m.start == (0, 0) and m.goal == (m.height - 1, m.width - 1)
