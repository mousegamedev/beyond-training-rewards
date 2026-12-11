"""End-to-end smoke test: prepare -> train (tiny budget) -> evaluate -> analyze -> figures."""
import json

import pandas as pd

from experiment_manager import Experiment, analyze, evaluate_all, load_results, prepare_experiment, train_all
from visualization import save_figure, standard_figures

TINY = {
    "name": "pytest", "master_seed": 3, "seeds": [0, 1], "agents": ["A", "B", "C"],
    "total_timesteps": 512, "eval_freq": 256, "checkpoint_freq": 512, "n_workers": 1,
    "ppo": {"n_steps": 64, "n_envs": 2, "batch_size": 64, "n_epochs": 1},
    "evaluation": {"n_validation_maps": 4, "n_train_dist_maps": 4, "n_test_maps": 6, "n_maps_per_condition": 4,
                   "density_shift": [0.3, 0.4], "size_shift": [6, 12]},
    "curriculum": {"min_episodes_per_level": 2, "window": 2},
}


def test_full_pipeline(tmp_path):
    exp = prepare_experiment(TINY, tmp_path)
    manifest = exp.suites()
    assert manifest["integrity"]["all_heldout_disjoint"]
    assert manifest["integrity"]["train_reference_overlap_with_heldout"] == 0

    train_all(exp, n_workers=1, log=lambda m: None)
    assert len(exp.completed_runs()) == 6
    for a, s in exp.completed_runs():
        summ = json.loads((exp.run_dir(a, s) / "run_summary.json").read_text())
        assert summ["heldout_overlap_count"] == 0
        assert summ["actual_timesteps"] == 512  # equal interaction budget
        assert (exp.run_dir(a, s) / "model_final.zip").exists()
    # Same PPO seed for A/B/C at the same seed index (common initialisation)
    seeds = {a: json.loads((exp.run_dir(a, 0) / "run_summary.json").read_text())["seed"] for a in "ABC"}
    assert len(set(seeds.values())) == 1
    assert (exp.run_dir("C", 0) / "curriculum_events.csv").exists()

    evaluate_all(exp, n_workers=1, log=lambda m: None)
    out = analyze(exp, log=lambda m: None)
    ep = out["episodes"]
    # Identical test maps for every agent and seed
    iid = ep[ep.experiment == "E2_iid"]
    hashes = iid.groupby(["agent", "seed"])["map_hash"].apply(tuple)
    assert hashes.nunique() == 1
    assert set(out["seed_summary"]["experiment"]) == {"train_dist", "E2_iid", "E3_density", "E4_size"}
    assert len(out["generalization_gap"]) == 6
    assert (exp.results_dir / "summary.md").exists()

    figs = standard_figures(load_results(exp), exp.config)
    assert "E2_success" in figs and "E3_density_shift" in figs
    paths = save_figure(figs["E2_success"], exp.figures_dir / "E2_success")
    assert all(p.exists() for p in paths)


def test_reevaluation_is_reproducible(tmp_path):
    cfg = {**TINY, "agents": ["B"], "seeds": [0]}
    exp = prepare_experiment(cfg, tmp_path)
    train_all(exp, 1, log=lambda m: None)
    evaluate_all(exp, 1, log=lambda m: None)
    first = pd.read_csv(exp.run_dir("B", 0) / "eval_episodes.csv")
    evaluate_all(exp, 1, log=lambda m: None)
    second = pd.read_csv(exp.run_dir("B", 0) / "eval_episodes.csv")
    pd.testing.assert_frame_equal(first, second)


def test_map_sets_reproducible_from_config(tmp_path):
    a = prepare_experiment(TINY, tmp_path / "a")
    b = prepare_experiment(Experiment(a.dir).config, tmp_path / "b")
    for name in ("test_iid", "validation", "fixed_map"):
        assert [m.map_hash() for m in a.load_suite(name)] == [m.map_hash() for m in b.load_suite(name)]
