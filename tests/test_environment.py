import numpy as np
import pytest

from environment import GridMap, GridWorldEnv, RewardConfig, bfs_shortest_path
from environment_generator import FixedMapSource


def corridor():
    # 3x3, obstacle in the centre; start top-left, goal top-right.
    obs = np.zeros((3, 3), dtype=bool)
    obs[1, 1] = True
    return GridMap(obs, (0, 0), (0, 2))


def make_env(grid, **kw):
    return GridWorldEnv(FixedMapSource(grid), max_grid_size=5, **kw)


def test_bfs_finds_shortest_path_and_detects_unsolvable():
    g = corridor()
    assert g.optimal_steps() == 2
    blocked = np.zeros((3, 3), dtype=bool)
    blocked[:, 1] = True
    assert bfs_shortest_path(blocked, (0, 0), (0, 2)) is None


def test_reward_for_steps_collisions_goal():
    env = make_env(corridor())
    env.reset(seed=0)
    r = RewardConfig()
    _, rew, term, trunc, info = env.step(0)  # up: wall
    assert rew == pytest.approx(r.step + r.collision) and info["collisions"] == 1 and env.agent_pos == (0, 0)
    _, rew, term, _, _ = env.step(3)  # right
    assert rew == pytest.approx(r.step) and not term
    _, rew, term, _, info = env.step(3)  # right -> goal
    assert term and info["is_success"] and rew == pytest.approx(r.step + r.goal)


def test_obstacle_collision_keeps_position():
    g = corridor()
    env = make_env(g)
    env.reset(seed=0)
    env.step(1)  # down to (1,0)
    _, rew, *_ = env.step(3)  # right into obstacle (1,1)
    assert env.agent_pos == (1, 0)
    assert rew == pytest.approx(RewardConfig().step + RewardConfig().collision)


def test_timeout_penalty_and_truncation():
    env = make_env(corridor(), max_steps=3)
    env.reset(seed=0)
    for _ in range(2):
        _, _, term, trunc, _ = env.step(0)
        assert not (term or trunc)
    _, rew, term, trunc, info = env.step(0)
    assert trunc and not term and not info["is_success"]
    r = RewardConfig()
    assert rew == pytest.approx(r.step + r.collision + r.timeout)


@pytest.mark.parametrize("mode,shape", [("egocentric", (3, 9, 9)), ("global", (4, 5, 5))])
def test_observation_shapes_and_content(mode, shape):
    env = make_env(corridor(), obs_mode=mode)
    obs, _ = env.reset(seed=0)
    assert obs.shape == shape and env.observation_space.contains(obs)
    if mode == "egocentric":
        c = 4  # centre of a 9x9 window
        assert obs[1, c + 0, c + 2] == 1  # goal is two cells to the right
        assert obs[0, c + 1, c + 1] == 1  # obstacle diagonal down-right
        assert obs[0, c - 1, c] == 1  # outside the map above the agent counts as blocked
        assert obs[2, c, c] == 1
    else:
        assert obs[1, 0, 0] == 1 and obs[2, 0, 2] == 1 and obs[0, 4, 4] == 1 and obs[3, 4, 4] == 0


def test_rejects_maps_larger_than_architecture():
    big = GridMap(np.zeros((6, 6), dtype=bool), (0, 0), (5, 5))
    env = make_env(big)
    with pytest.raises(ValueError):
        env.reset(seed=0)


def test_map_hash_roundtrip():
    g = corridor()
    g2 = GridMap.from_dict(g.to_dict())
    assert g.map_hash() == g2.map_hash()
    moved = GridMap(g.obstacles, (2, 0), g.goal)
    assert moved.map_hash() != g.map_hash()


def test_gymnasium_env_checker():
    from gymnasium.utils.env_checker import check_env
    check_env(make_env(corridor()), skip_render_check=True)
