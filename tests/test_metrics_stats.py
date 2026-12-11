import numpy as np
import pandas as pd
import pytest

from metrics import generalization_gap, normalized_auc, per_seed_summary, steps_to_threshold, summarize_episodes
from statistical_analysis import cliffs_delta, describe, hedges_g, holm, pairwise_comparisons


def episodes():
    return pd.DataFrame({
        "success": [True, True, False, True],
        "reward": [0.9, 0.8, -1.2, 0.7],
        "steps": [10, 20, 80, 30],
        "optimal_steps": [10, 10, 12, 15],
        "collisions": [0, 1, 5, 2],
        "path_efficiency": [1.0, 0.5, 0.0, 0.5],
    })


def test_summarize_episodes():
    m = summarize_episodes(episodes())
    assert m["success_rate"] == 0.75 and m["failure_rate"] == 0.25
    assert m["mean_steps_to_goal"] == pytest.approx(20.0)  # successes only
    assert m["mean_reward"] == pytest.approx(0.3)


def test_steps_to_goal_is_nan_not_imputed_when_no_success():
    df = episodes().assign(success=False)
    assert np.isnan(summarize_episodes(df)["mean_steps_to_goal"])


def test_generalization_gap():
    seed_df = pd.DataFrame([
        {"experiment": "train_dist", "agent": "A", "seed": 0, "mean_reward": 0.9, "success_rate": 1.0},
        {"experiment": "E2_iid", "agent": "A", "seed": 0, "mean_reward": -0.5, "success_rate": 0.2},
    ])
    g = generalization_gap(seed_df)
    assert g["gap_reward"].iloc[0] == pytest.approx(1.4) and g["gap_success"].iloc[0] == pytest.approx(0.8)


def test_curve_metrics():
    c = pd.DataFrame({"timestep": [0, 10, 20], "val_success_rate": [0.0, 0.5, 1.0]})
    assert steps_to_threshold(c, 0.5) == 10
    assert np.isnan(steps_to_threshold(c, 1.1))
    assert normalized_auc(c) == pytest.approx(0.5)


def test_describe_ci_matches_t_distribution():
    d = describe([1, 2, 3, 4, 5])
    assert d["mean"] == 3 and d["std"] == pytest.approx(np.std([1, 2, 3, 4, 5], ddof=1))
    assert d["ci_high"] - d["mean"] == pytest.approx(2.776445 * d["sem"], rel=1e-5)
    assert np.isnan(describe([1.0])["ci_low"])


def test_effect_sizes():
    assert cliffs_delta([3, 4, 5], [0, 1, 2]) == 1.0
    assert cliffs_delta([1, 2], [1, 2]) == 0.0
    assert hedges_g([1, 2, 3], [1, 2, 3]) == 0.0
    assert hedges_g([4, 5, 6], [1, 2, 3]) > 2


def test_holm_correction():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_pairwise_detects_clear_difference_and_not_noise():
    rng = np.random.default_rng(0)
    rows = [{"experiment": "E", "condition": "c", "agent": a, "seed": s, "m": v}
            for a, mu in (("A", 0.1), ("B", 0.9), ("C", 0.9)) for s, v in enumerate(rng.normal(mu, 0.02, 5))]
    p = pairwise_comparisons(pd.DataFrame(rows), ["m"])
    ab = p[(p.group_1 == "A") & (p.group_2 == "B")].iloc[0]
    bc = p[(p.group_1 == "B") & (p.group_2 == "C")].iloc[0]
    assert ab["significant"] and not bc["significant"]


def test_per_seed_summary_groups():
    df = pd.concat([episodes().assign(experiment="E2_iid", condition="iid", agent=a, seed=s)
                    for a in "AB" for s in range(2)])
    out = per_seed_summary(df)
    assert len(out) == 4 and set(out["agent"]) == {"A", "B"}
