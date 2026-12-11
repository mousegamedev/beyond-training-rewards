"""Streamlit research dashboard: Beyond Training Rewards.

Run with::

    streamlit run app.py

Every number and chart shown here is computed from files in an experiment
directory (``experiments/<name>``). When results are missing, the dashboard says
so; it never fills gaps with invented values.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from agents import AGENT_DESCRIPTIONS, AGENT_LABELS, AGENT_TYPES, PPOHyperparameters
from environment import ACTION_NAMES, GridMap, RewardConfig
from environment_generator import EnvironmentGenerator, GeneratorConfig, hashes_of, load_maps
from experiment_manager import (DEFAULT_EXPERIMENTS_DIR, ROOT, Experiment, build_run_config, env_kwargs_from,
                                list_experiments, load_config, load_model, load_results, prepare_experiment)
from metrics import METRIC_LABELS, per_seed_summary, summarize_episodes
from visualization import (AGENT_NAMES, plot_grid, plot_learning_curves, plot_map_gallery, plot_metric_bars,
                           plot_seed_heatmap, plot_seed_scatter, plot_shift_curve, save_figure, standard_figures)

st.set_page_config(page_title="Beyond Training Rewards – RL Generalization", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1300px;}
    h1, h2, h3 {font-weight: 600; letter-spacing: -0.01em;}
    .measured {border-left: 3px solid #257de0; padding: 0.3rem 0.8rem; background: #f4f8fd; margin: 0.4rem 0 1rem 0;
               font-size: 0.9rem;}
    .illustrative {border-left: 3px solid #f2a600; padding: 0.3rem 0.8rem; background: #fdf8ec; margin: 0.4rem 0 1rem 0;
                   font-size: 0.9rem;}
    .small {font-size: 0.85rem; color: #666;}
    </style>
    """,
    unsafe_allow_html=True,
)

PAGES = ["1 · Overview", "2 · Environment simulator", "3 · Agent training", "4 · Generalization testing",
         "5 · Results & comparison", "6 · Statistical analysis", "7 · Export"]
CONFIG_DIR = ROOT / "configs"


# ------------------------------------------------------------------ helpers
def measured_note(exp: Experiment, extra: str = "") -> None:
    st.markdown(f"<div class='measured'><b>Measured results</b> from experiment <code>{exp.dir.name}</code>. {extra}</div>",
                unsafe_allow_html=True)


def illustrative_note(text: str) -> None:
    st.markdown(f"<div class='illustrative'><b>Illustrative / exploratory</b> – {text}</div>", unsafe_allow_html=True)


def dir_mtime(p: Path) -> float:
    return max((f.stat().st_mtime for f in p.glob("*.csv")), default=0.0) if p.exists() else 0.0


@st.cache_data(show_spinner=False)
def cached_results(exp_dir: str, _mtime: float) -> dict[str, pd.DataFrame]:
    return load_results(Experiment(exp_dir))


@st.cache_resource(show_spinner=False)
def cached_model(path: str, _mtime: float):
    return load_model(path)


def get_results(exp: Experiment) -> dict[str, pd.DataFrame]:
    return cached_results(str(exp.dir), dir_mtime(exp.results_dir))


def show_fig(fig: plt.Figure) -> None:
    st.pyplot(fig, clear_figure=True, width="stretch")
    plt.close(fig)


def fmt_ci(d: pd.Series) -> str:
    if not np.isfinite(d.get("ci_low", np.nan)):
        return f"{d['mean']:.3f} (n={int(d['n'])})"
    return f"{d['mean']:.3f} [{d['ci_low']:.3f}, {d['ci_high']:.3f}]"


def select_experiment() -> Experiment | None:
    exps = list_experiments(DEFAULT_EXPERIMENTS_DIR)
    st.sidebar.markdown("### Experiment")
    if not exps:
        st.sidebar.info("No experiments yet. Create one on the *Agent training* page.")
        return None
    names = [p.name for p in exps]
    default = names.index(st.session_state["exp"]) if st.session_state.get("exp") in names else 0
    name = st.sidebar.selectbox("Active experiment", names, index=default, label_visibility="collapsed")
    st.session_state["exp"] = name
    exp = Experiment(DEFAULT_EXPERIMENTS_DIR / name)
    status = exp.status()
    done, total = len(exp.completed_runs()), len(exp.runs())
    st.sidebar.caption(f"Status: **{status.get('phase', 'unknown')}** · runs {done}/{total}")
    st.sidebar.caption(f"Budget: {exp.config['total_timesteps']:,} steps/run · seeds {exp.config['seeds']}")
    return exp


def run_label(run_dir: Path) -> str:
    return run_dir.name


def agent_of_run(run_dir: Path) -> str:
    s = json.loads((run_dir / "run_summary.json").read_text()) if (run_dir / "run_summary.json").exists() else {}
    return s.get("agent_type", run_dir.name.split("_")[0].replace("custom-", ""))


# ------------------------------------------------------------------ page 1
def page_overview(exp: Experiment | None) -> None:
    st.title("Beyond Training Rewards")
    st.markdown("#### Does procedural environment randomization improve out-of-distribution generalization of PPO agents?")
    st.markdown(
        "> *To what extent does procedural environment randomization improve the out-of-distribution "
        "generalization and robustness of Proximal Policy Optimization (PPO) agents in grid-world navigation tasks?*")
    c1, c2, c3 = st.columns(3)
    for col, a in zip((c1, c2, c3), AGENT_TYPES):
        with col:
            st.markdown(f"**{AGENT_LABELS[a]}**")
            st.caption(AGENT_DESCRIPTIONS[a])

    st.subheader("Experiments")
    st.dataframe(pd.DataFrame([
        ("E1", "Training performance", "Training reward, success, episode length, validation curves, sample efficiency, curriculum events"),
        ("E2", "Unseen-map generalization", "Held-out maps from the training distribution (identical set for all agents)"),
        ("E3", "Obstacle-density shift", "Held-out maps at fixed densities, including values above the training range"),
        ("E4", "Structural generalization", "Held-out maps of other grid sizes, up to the architectural maximum"),
        ("E5", "Seed reproducibility", "Independent seeds per agent; statistics use the seed as the unit of analysis"),
    ], columns=["ID", "Experiment", "What is measured"]), hide_index=True, width="stretch")

    if exp is None:
        st.info("No experiment selected. Create or run one on the *Agent training* page.")
        return
    cfg = exp.config
    st.subheader("Training configuration")
    c1, c2 = st.columns(2)
    with c1:
        env = cfg["environment"]
        tr = cfg["train_distribution"]
        st.markdown("**Environment and data splits**")
        st.dataframe(pd.DataFrame({
            "Parameter": ["Training grid sizes", "Training obstacle density", "Min. start–target path length",
                          "Observation", "Max. supported grid size", "Episode limit", "Interaction budget / run",
                          "Seeds", "Master seed", "Evaluated policy"],
            "Value": [str(tr["sizes"]), str(tr["density_range"]), str(tr["min_distance"]), env["obs_mode"],
                      f"{env['max_grid_size']}×{env['max_grid_size']}", f"{env['max_steps_multiplier']} × (h + w)",
                      f"{cfg['total_timesteps']:,}", str(cfg["seeds"]), str(cfg["master_seed"]),
                      f"{cfg['evaluate_model']} (deterministic={cfg['evaluation']['deterministic']})"],
        }), hide_index=True, width="stretch")
        st.markdown("**Reward function**")
        r = env["rewards"]
        st.dataframe(pd.DataFrame({
            "Event": ["Reach target", "Each step", "Move into obstacle / wall", "Exceed max. episode length"],
            "Reward": [r["goal"], r["step"], r["collision"], r["timeout"]]}), hide_index=True, width="stretch")
    with c2:
        st.markdown("**PPO hyper-parameters (identical for A, B, C)**")
        st.dataframe(pd.DataFrame({"Hyper-parameter": list(cfg["ppo"].keys()),
                                   "Value": [str(v) for v in cfg["ppo"].values()]}), hide_index=True, width="stretch")

    res = get_results(exp)
    st.subheader("Overall agent comparison")
    desc = res.get("stats_descriptive")
    if desc is None or desc.empty:
        st.info("No analysed results for this experiment yet. Run training and evaluation first.")
        return
    measured_note(exp, "Mean across seeds with 95% t-confidence interval.")
    ev = cfg["evaluation"]
    hi_d = f"{max(ev['density_shift']):.2f}"
    rows = []
    for a in [x for x in AGENT_TYPES if x in set(desc["agent"])]:
        def get(experiment, condition, metric):
            d = desc[(desc["agent"] == a) & (desc["experiment"] == experiment) &
                     (desc["condition"].astype(str) == str(condition)) & (desc["metric"] == metric)]
            return fmt_ci(d.iloc[0]) if len(d) else "–"
        rows.append({"Agent": AGENT_LABELS[a],
                     "Train-dist. success": get("train_dist", "own_training_distribution", "success_rate"),
                     "E2 unseen success": get("E2_iid", "iid", "success_rate"),
                     f"E3 success @ density {hi_d}": get("E3_density", hi_d, "success_rate"),
                     "Gap G (reward)": get("gap", "train_vs_iid", "gap_reward"),
                     "Validation AUC": get("E1_training", "validation", "val_auc")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    summary = exp.results_dir / "summary.md"
    if summary.exists():
        with st.expander("Generated experiment summary (summary.md)"):
            st.markdown(summary.read_text())


# ------------------------------------------------------------------ page 2
def page_simulator(exp: Experiment | None) -> None:
    st.title("Environment simulator")
    max_size = exp.config["environment"]["max_grid_size"] if exp else 12
    left, right = st.columns([1, 2])
    with left:
        source = st.radio("Map source", ["Generate new map", "Held-out test set"] if exp else ["Generate new map"],
                          horizontal=True)
        if source == "Generate new map":
            size = st.slider("Grid size", 4, max_size, 10)
            density = st.slider("Obstacle density", 0.0, 0.5, 0.20, 0.01)
            min_dist = st.slider("Minimum shortest-path length", 1, 2 * size - 2, 2)
            seed = st.number_input("Generator seed", 0, 2**31 - 1, 0, step=1)
            if st.button("Generate", type="primary") or "sim_grid" not in st.session_state:
                gen = EnvironmentGenerator(GeneratorConfig(sizes=(size,), density_range=(density, density),
                                                           min_distance=min_dist))
                try:
                    st.session_state["sim_grid"] = gen.generate(np.random.default_rng(int(seed)))
                    st.session_state.pop("sim_traj", None)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Could not generate a solvable map: {e}")
            if st.button("Random seed"):
                st.session_state["sim_grid"] = EnvironmentGenerator(
                    GeneratorConfig(sizes=(size,), density_range=(density, density), min_distance=min_dist)
                ).generate(np.random.default_rng())
                st.session_state.pop("sim_traj", None)
        else:
            suites = [k for k in exp.suites()["suites"]]
            suite = st.selectbox("Map set", suites)
            maps = exp.load_suite(suite)
            idx = st.number_input(f"Map index (0–{len(maps) - 1})", 0, len(maps) - 1, 0)
            st.session_state["sim_grid"] = maps[int(idx)]
            if st.session_state.get("sim_last") != (suite, idx):
                st.session_state.pop("sim_traj", None)
            st.session_state["sim_last"] = (suite, idx)

        grid: GridMap | None = st.session_state.get("sim_grid")
        if grid is not None:
            st.caption(f"{grid.height}×{grid.width} · density {grid.density:.2f} · shortest path "
                       f"{grid.optimal_steps()} steps · solvable: {grid.is_solvable()} · hash `{grid.map_hash()}`")

        st.markdown("---")
        st.markdown("**Run a trained agent on this map**")
        runs = exp.all_run_dirs() if exp else []
        if not runs:
            st.caption("No trained models in this experiment yet.")
        else:
            run = st.selectbox("Trained policy", runs, format_func=run_label)
            which = st.radio("Checkpoint", ["model_final.zip", "model_best_val.zip"], horizontal=True)
            deterministic = st.checkbox("Greedy (deterministic) actions", True)
            if st.button("Roll out policy") and grid is not None:
                from evaluation import rollout_trajectory
                with st.spinner("Running episode…"):
                    try:
                        model = cached_model(str(run / which), (run / which).stat().st_mtime)
                        st.session_state["sim_traj"] = rollout_trajectory(model, grid, env_kwargs_from(exp.config),
                                                                          deterministic)
                        st.session_state["sim_traj_run"] = run.name
                    except Exception as e:  # noqa: BLE001
                        st.error(f"Rollout failed: {e}")
    with right:
        grid = st.session_state.get("sim_grid")
        traj = st.session_state.get("sim_traj")
        if grid is None:
            st.info("Generate a map to begin.")
            return
        if traj:
            n = len(traj["trajectory"]) - 1
            k = st.slider("Step", 0, n, n, key="sim_step")
            placeholder = st.empty()
            c1, c2 = st.columns(2)
            c3, c4 = st.columns(2)
            c1.metric("Outcome", "Success" if traj["success"] else ("Timeout" if traj["timeout"] else "–"))
            c2.metric("Steps", f"{traj['steps']} / {traj['max_steps']}")
            c3.metric("Shortest path", traj["optimal_steps"])
            c4.metric("Return", f"{traj['reward']:.2f}")
            play = st.button("▶ Play episode")
            if play:
                for i in range(n + 1):
                    with placeholder.container():
                        show_fig(plot_grid(grid, traj["trajectory"], i,
                                           title=f"{st.session_state.get('sim_traj_run')} · step {i}/{n}"))
                    time.sleep(0.12)
            else:
                with placeholder.container():
                    action = ACTION_NAMES[traj["actions"][k - 1]] if k > 0 else "start"
                    show_fig(plot_grid(grid, traj["trajectory"], k,
                                       title=f"{st.session_state.get('sim_traj_run')} · step {k}/{n} · last action: {action}"))
            st.caption(f"Collisions: {traj['collisions']}. The orange line is the path taken so far.")
        else:
            show_fig(plot_grid(grid))
        with st.expander("Environment parameters and reward function"):
            r = RewardConfig()
            st.markdown(f"Actions: up, down, left, right. Episode limit: 4 × (height + width) = "
                        f"{int(4 * (grid.height + grid.width))} steps for this map.  \n"
                        f"Rewards: target **{r.goal:+}**, per step **{r.step:+}**, collision **{r.collision:+}** "
                        f"(agent stays in place), timeout **{r.timeout:+}**.")
        if st.checkbox("Show a gallery of maps from the training distribution"):
            illustrative_note("random samples from the generator for inspection, not used in any experiment.")
            tr = GeneratorConfig.from_dict(exp.config["train_distribution"]) if exp else GeneratorConfig()
            maps = EnvironmentGenerator(tr).generate_set(8, int(time.time()))
            show_fig(plot_map_gallery(maps))


# ------------------------------------------------------------------ page 3
def _launch_background(args: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as fh:
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
        subprocess.Popen([sys.executable, str(ROOT / "experiment_manager.py"), *args], stdout=fh, stderr=subprocess.STDOUT,
                         cwd=str(ROOT), creationflags=flags)


def page_training(exp: Experiment | None) -> None:
    st.title("Agent training")
    tab_new, tab_single, tab_full = st.tabs(["Create experiment", "Train a single agent", "Run full experiment"])

    with tab_new:
        st.markdown("Create an experiment directory from a configuration file. This generates and freezes all "
                    "validation and test map sets (identical for every agent) before any training happens.")
        configs = sorted(CONFIG_DIR.glob("*.yaml"))
        cfg_path = st.selectbox("Base configuration", configs, format_func=lambda p: p.name)
        base = load_config(cfg_path) if cfg_path else {}
        c1, c2, c3 = st.columns(3)
        name = c1.text_input("Experiment name", base.get("name", "experiment"))
        steps = c2.number_input("Interaction budget per run", 2048, 10_000_000, int(base.get("total_timesteps", 200_000)), 2048)
        n_seeds = c3.number_input("Number of seeds", 1, 20, len(base.get("seeds", [0, 1, 2, 3, 4])))
        c1, c2, c3 = st.columns(3)
        master = c1.number_input("Master seed", 0, 2**31 - 1, int(base.get("master_seed", 2026)))
        workers = c2.number_input("Parallel workers", 1, 32, int(base.get("n_workers", 4)))
        agents = c3.multiselect("Agents", list(AGENT_TYPES), base.get("agents", list(AGENT_TYPES)))
        with st.expander("Full configuration (YAML)"):
            st.json(base, expanded=False)
        if st.button("Create experiment", type="primary"):
            cfg = {**base, "name": name, "total_timesteps": int(steps), "seeds": list(range(int(n_seeds))),
                   "master_seed": int(master), "n_workers": int(workers), "agents": agents}
            with st.spinner("Generating held-out map sets…"):
                try:
                    new = prepare_experiment(cfg, DEFAULT_EXPERIMENTS_DIR)
                    st.session_state["exp"] = new.dir.name
                    integ = new.suites()["integrity"]
                    st.success(f"Created `{new.dir.name}`. Held-out sets pairwise disjoint: "
                               f"{integ['all_heldout_disjoint']}.")
                except Exception as e:  # noqa: BLE001
                    st.error(f"Could not create experiment: {e}")

    if exp is None:
        with tab_single:
            st.info("Create an experiment first.")
        with tab_full:
            st.info("Create an experiment first.")
        return

    with tab_single:
        st.markdown("Train one PPO agent interactively. Runs trained with the experiment's own settings and a "
                    "configured seed index are saved as `<agent>_seed<k>` and become part of the experiment; runs "
                    "with modified hyper-parameters are saved as `custom-…` and are **excluded** from the "
                    "equal-budget comparison (they can still be evaluated on page 4).")
        c1, c2, c3 = st.columns(3)
        agent = c1.selectbox("Agent", AGENT_TYPES, format_func=lambda a: AGENT_LABELS[a])
        seed = c2.number_input("Seed index", 0, 10_000, 0)
        steps = c3.number_input("Timesteps", 2048, 5_000_000, int(exp.config["total_timesteps"]), 2048)
        hp = exp.config["ppo"]
        with st.expander("PPO hyper-parameters"):
            c1, c2, c3, c4 = st.columns(4)
            lr = c1.number_input("Learning rate", 1e-6, 1e-1, float(hp["learning_rate"]), format="%.6f")
            ent = c2.number_input("Entropy coef.", 0.0, 1.0, float(hp["ent_coef"]), format="%.4f")
            n_envs = c3.number_input("Parallel envs", 1, 64, int(hp["n_envs"]))
            n_steps = c4.number_input("Rollout steps / env", 16, 8192, int(hp["n_steps"]))
        overrides = {"learning_rate": lr, "ent_coef": ent, "n_envs": int(n_envs), "n_steps": int(n_steps)}
        standard = (all(float(overrides[k]) == float(hp[k]) for k in overrides) and
                    int(steps) == int(exp.config["total_timesteps"]) and int(seed) in exp.config["seeds"]
                    and agent in exp.config["agents"])
        out_name = f"{agent}_seed{seed}" if standard else f"custom-{agent}_seed{seed}_{datetime.now():%H%M%S}"
        out_dir = exp.dir / "runs" / out_name
        st.caption(f"Output: `runs/{out_name}`" + ("" if standard else " (custom run)"))
        if standard and (out_dir / "run_summary.json").exists():
            st.warning("This run already exists; training again will overwrite it.")
        if st.button("Start training", type="primary"):
            from training import train_agent
            rc = build_run_config(exp, agent, int(seed), int(steps), overrides)
            bar = st.progress(0.0, text="Starting…")
            chart = st.empty()
            curve: list[dict] = []

            def progress(d: dict) -> None:
                bar.progress(min(d["timestep"] / d["total"], 1.0),
                             text=f"{d['timestep']:,} / {d['total']:,} steps")
                if "val_success_rate" in d:
                    curve.append({"timestep": d["timestep"], "validation success": d["val_success_rate"]})
                    chart.line_chart(pd.DataFrame(curve).set_index("timestep"))
            try:
                t0 = time.time()
                summary = train_agent(rc, out_dir, progress)
                summary["seed_index"] = int(seed)
                (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
                bar.progress(1.0, text=f"Finished in {time.time() - t0:.0f}s")
                st.success(f"Saved model to `runs/{out_name}` · final validation success "
                           f"{summary['final_val_success_rate']:.3f}")
                st.json(summary, expanded=False)
            except Exception as e:  # noqa: BLE001
                st.error(f"Training failed: {e}")

        st.markdown("#### Learning curves of trained runs")
        runs = [r for r in exp.all_run_dirs() if (r / "validation_curve.csv").exists()]
        if runs:
            sel = st.multiselect("Runs", runs, default=runs[: min(6, len(runs))], format_func=run_label)
            frames = []
            for r in sel:
                c = pd.read_csv(r / "validation_curve.csv")
                c["agent"], c["seed"] = agent_of_run(r), r.name
                frames.append(c)
            if frames:
                show_fig(plot_learning_curves(pd.concat(frames), title="Validation success (selected runs)"))
        else:
            st.caption("No trained runs yet.")

    with tab_full:
        st.markdown("Train every (agent, seed) run of this experiment that is not yet complete, evaluate all runs "
                    "on the frozen test sets and compute statistics. Runs in a background process; this page shows "
                    "its progress.")
        log = exp.dir / "dashboard_run.log"
        c1, c2 = st.columns(2)
        if c1.button("Start / resume full experiment", type="primary"):
            _launch_background(["resume", "--exp-dir", str(exp.dir)], log)
            st.success("Started in the background.")
            time.sleep(1)
        if c2.button("Re-run analysis only"):
            _launch_background(["analyze", "--exp-dir", str(exp.dir)], log)
            st.success("Analysis started.")
        status = exp.status()
        done, total = len(exp.completed_runs()), len(exp.runs())
        st.progress(done / max(total, 1), text=f"Phase: {status.get('phase')} · completed runs {done}/{total}")
        if st.button("Refresh"):
            st.rerun()
        if log.exists():
            st.code("\n".join(log.read_text(errors="replace").splitlines()[-25:]) or "(no output yet)")
        rs = [json.loads((exp.run_dir(a, s) / "run_summary.json").read_text()) | {"run": f"{a}_seed{s}"}
              for a, s in exp.completed_runs()]
        if rs:
            st.dataframe(pd.DataFrame(rs)[["run", "actual_timesteps", "wall_time_s", "n_training_episodes",
                                           "n_unique_training_maps", "heldout_overlap_count",
                                           "best_val_success_rate", "final_val_success_rate"]],
                         hide_index=True, width="stretch")


# ------------------------------------------------------------------ page 4
def page_testing(exp: Experiment | None) -> None:
    st.title("Generalization testing")
    if exp is None or not exp.all_run_dirs():
        st.info("No trained models available. Train agents on page 3 first.")
        return
    runs = exp.all_run_dirs()
    sel = st.multiselect("Trained policies to evaluate", runs, default=runs, format_func=run_label)
    mode = st.radio("Test maps", ["Frozen held-out test set (identical for all agents)", "Generate a custom test set"],
                    horizontal=True)
    max_size = exp.config["environment"]["max_grid_size"]
    if mode.startswith("Frozen"):
        suites = [k for k, v in exp.suites()["suites"].items() if v["kind"] == "test"]
        suite = st.selectbox("Test set", suites)
        maps = exp.load_suite(suite)
        st.caption(f"{len(maps)} maps · mean density {np.mean([m.density for m in maps]):.3f} · "
                   f"guaranteed disjoint from all training maps")
        label = suite
    else:
        c1, c2, c3, c4 = st.columns(4)
        density = c1.slider("Obstacle density", 0.0, 0.5, 0.35, 0.01)
        size = c2.slider(f"Grid size (max {max_size})", 4, max_size, 10)
        n = c3.number_input("Number of maps", 5, 1000, 100)
        seed = c4.number_input("Seed", 0, 2**31 - 1, 12345)
        st.caption(f"Grid sizes above {max_size} are not offered: the observation architecture cannot represent them.")
        tr = GeneratorConfig.from_dict(exp.config["train_distribution"])
        gcfg = GeneratorConfig(sizes=(size,), density_range=(density, density), min_distance=tr.min_distance)
        try:
            maps = EnvironmentGenerator(gcfg).generate_set(int(n), int(seed))
        except Exception as e:  # noqa: BLE001
            st.error(f"Map generation failed: {e}")
            return
        # Remove any map seen during training by any selected run, for a valid held-out test.
        seen: set[str] = set()
        for r in sel:
            p = r / "train_map_hashes.txt"
            if p.exists():
                seen |= set(filter(None, p.read_text().splitlines()))
        overlap = [m for m in maps if m.map_hash() in seen]
        maps = [m for m in maps if m.map_hash() not in seen]
        st.caption(f"{len(maps)} maps after removing {len(overlap)} that appeared in the selected runs' training data.")
        label = f"custom_d{density:.2f}_s{size}_n{n}_seed{seed}"
        illustrative_note("custom test sets are exploratory and are not part of the pre-registered E2–E4 suites.")
    with st.expander("Preview test maps"):
        show_fig(plot_map_gallery(maps[:8]))

    if st.button("Evaluate", type="primary", disabled=not sel or not maps):
        from evaluation import evaluate_on_maps
        frames = []
        bar = st.progress(0.0)
        for i, r in enumerate(sel):
            bar.progress(i / len(sel), text=f"Evaluating {r.name}…")
            try:
                model = cached_model(str(r / "model_final.zip"), (r / "model_final.zip").stat().st_mtime)
                df = evaluate_on_maps(model, maps, env_kwargs_from(exp.config), exp.config["evaluation"]["deterministic"])
                df.insert(0, "run", r.name)
                df.insert(1, "agent", agent_of_run(r))
                frames.append(df)
            except Exception as e:  # noqa: BLE001
                st.error(f"{r.name}: {e}")
        bar.progress(1.0, text="Done")
        if frames:
            st.session_state["test_result"] = (label, pd.concat(frames, ignore_index=True))
            out = exp.results_dir / "custom_evals"
            out.mkdir(parents=True, exist_ok=True)
            st.session_state["test_result"][1].to_csv(out / f"{label}_{datetime.now():%Y%m%d-%H%M%S}.csv", index=False)

    if "test_result" in st.session_state:
        label, df = st.session_state["test_result"]
        st.subheader(f"Results · {label}")
        rows = [{"run": r, "agent": g["agent"].iloc[0], **summarize_episodes(g),
                 "timeout_rate": float(g["timeout"].mean())} for r, g in df.groupby("run")]
        table = pd.DataFrame(rows)
        st.dataframe(table.style.format(precision=3), hide_index=True, width="stretch")
        per_seed = table.rename(columns={"run": "seed"})
        c1, c2 = st.columns(2)
        with c1:
            show_fig(plot_metric_bars(per_seed, "success_rate", f"Success rate · {label}"))
        with c2:
            show_fig(plot_metric_bars(per_seed, "failure_rate", f"Failure rate (timeouts) · {label}"))
        st.caption("Failure = episode reached the step limit without finding the target. Saved to results/custom_evals/.")


# ------------------------------------------------------------------ page 5
def page_results(exp: Experiment | None) -> None:
    st.title("Results & comparison")
    if exp is None:
        st.info("No experiment selected.")
        return
    res = get_results(exp)
    if "seed_summary" not in res:
        st.info("This experiment has no evaluated results yet. Run the full experiment on page 3.")
        return
    measured_note(exp, "Lines/bars: mean across seeds; bands/whiskers: 95% CI (clipped to [0, 1] for rates); dots: individual seeds.")
    with st.spinner("Rendering figures…"):
        figs = standard_figures(res, exp.config)
    seed_df = res["seed_summary"]
    tabs = st.tabs(["E1 Training", "E2 Unseen maps", "E3 Density shift", "E4 Grid size", "Generalization gap",
                    "E5 Seeds"])
    with tabs[0]:
        c1, c2 = st.columns(2)
        for i, k in enumerate(["E1_training_reward", "E1_training_success", "E1_validation_success",
                               "E1_training_length", "E1_sample_efficiency_auc", "E1_curriculum"]):
            if k in figs:
                with (c1 if i % 2 == 0 else c2):
                    show_fig(figs[k])
        st.caption("Training curves are measured on each agent's *own* training distribution (stochastic policy); "
                   f"validation curves use the same {exp.config['evaluation']['n_validation_maps']} held-out maps and greedy actions for all agents.")
        if "sample_efficiency" in res:
            st.dataframe(res["sample_efficiency"], hide_index=True, width="stretch")
        if "curriculum_events" in res:
            with st.expander("Curriculum events (Agent C): when and why difficulty increased"):
                st.dataframe(res["curriculum_events"], hide_index=True, width="stretch")
    with tabs[1]:
        c1, c2 = st.columns(2)
        with c1:
            show_fig(figs["E2_success"])
            show_fig(figs["E2_steps_to_goal"])
        with c2:
            show_fig(figs["E2_reward"])
            if "E2_excess_length" in figs:
                show_fig(figs["E2_excess_length"])
        st.dataframe(seed_df[seed_df["experiment"] == "E2_iid"], hide_index=True, width="stretch")
    with tabs[2]:
        show_fig(figs["E3_density_shift"])
        metric = st.selectbox("Metric", ["mean_reward", "path_efficiency", "mean_steps"], key="e3m")
        show_fig(plot_shift_curve(seed_df, "E3_density", metric, "Obstacle density", f"E3: {METRIC_LABELS[metric]}",
                                  tuple(exp.config["train_distribution"]["density_range"])))
    with tabs[3]:
        st.warning(f"Architectural limitation: the policy's observation is a fixed "
                   f"{2 * exp.config['environment']['max_grid_size'] - 1}×{2 * exp.config['environment']['max_grid_size'] - 1} "
                   f"egocentric window, so maps up to {exp.config['environment']['max_grid_size']}×"
                   f"{exp.config['environment']['max_grid_size']} can be represented. Larger maps were not tested and no "
                   "claim is made about them." if exp.config["environment"]["obs_mode"] == "egocentric" else
                   "Architectural limitation: global observation padded to the maximum grid size; larger maps unsupported.")
        show_fig(figs["E4_size_shift"])
    with tabs[4]:
        c1, c2 = st.columns(2)
        with c1:
            show_fig(figs["gap_reward"])
        with c2:
            show_fig(figs["gap_success"])
        st.caption("G = R_train − R_test. R_train: Agent A on its fixed training map; Agents B and C on fresh maps "
                   "from the training distribution. R_test: the frozen E2 test set. Same reward function and grid "
                   "size on both sides.")
        st.dataframe(res["generalization_gap"], hide_index=True, width="stretch")
    with tabs[5]:
        show_fig(figs["E5_seed_heatmap"])
        conds = seed_df[["experiment", "condition"]].drop_duplicates().astype(str).agg(" / ".join, axis=1).tolist()
        pick = st.selectbox("Condition", conds, index=conds.index("E2_iid / iid") if "E2_iid / iid" in conds else 0)
        e, c = pick.split(" / ")
        show_fig(plot_seed_scatter(seed_df, e, c))


# ------------------------------------------------------------------ page 6
def page_stats(exp: Experiment | None) -> None:
    st.title("Statistical analysis")
    if exp is None:
        st.info("No experiment selected.")
        return
    res = get_results(exp)
    if "stats_descriptive" not in res:
        st.info("No statistics yet; run the analysis first.")
        return
    measured_note(exp, "Unit of analysis: one independent training run (seed).")
    with st.expander("Methods", expanded=False):
        st.markdown(
            "- **Descriptives:** mean, SD, and two-sided 95% confidence interval from the t-distribution (df = n − 1).\n"
            "- **Omnibus test:** one-way ANOVA and Kruskal–Wallis H across the agents.\n"
            "- **Pairwise:** Welch's t-test (no equal-variance assumption) and Mann–Whitney U; p-values "
            "Holm–Bonferroni-corrected within each experiment × condition × metric family.\n"
            "- **Effect sizes:** Hedges' g (|g| < 0.2 negligible, < 0.5 small, < 0.8 medium, otherwise large) "
            "and Cliff's δ.\n"
            "- **Significance:** Holm-corrected Welch p < 0.05. With n = 5 seeds per group, power is limited; "
            "a non-significant result is *not* evidence of no difference.")
    desc, pair, omni = res["stats_descriptive"], res.get("stats_pairwise"), res.get("stats_omnibus")
    keys = desc[["experiment", "condition"]].drop_duplicates().astype(str)
    keys = keys.agg(" / ".join, axis=1).tolist()
    c1, c2 = st.columns(2)
    pick = c1.selectbox("Experiment / condition", keys, index=keys.index("E2_iid / iid") if "E2_iid / iid" in keys else 0)
    e, c = pick.split(" / ")
    sub = desc[(desc["experiment"] == e) & (desc["condition"].astype(str) == c)]
    metrics = sub["metric"].unique().tolist()
    metric = c2.selectbox("Metric", metrics, format_func=lambda m: METRIC_LABELS.get(m, m))

    st.subheader("Descriptive statistics")
    d = sub[sub["metric"] == metric][["agent", "n", "mean", "std", "sem", "ci_low", "ci_high"]]
    st.dataframe(d.rename(columns={"ci_low": "95% CI low", "ci_high": "95% CI high"}).style.format(precision=4),
                 hide_index=True, width="stretch")
    if omni is not None and len(omni):
        o = omni[(omni["experiment"] == e) & (omni["condition"].astype(str) == c) & (omni["metric"] == metric)]
        if len(o):
            o = o.iloc[0]
            if np.isfinite(o["anova_p"]):
                st.markdown(f"**Omnibus:** ANOVA F = {o['anova_F']:.3f}, p = {o['anova_p']:.4g}; "
                            f"Kruskal–Wallis H = {o['kruskal_H']:.3f}, p = {o['kruskal_p']:.4g}.")
            else:
                st.markdown("**Omnibus:** not computed (too few seeds or no variance).")

    st.subheader("Pairwise comparisons")
    if pair is None or pair.empty:
        st.info("No pairwise comparisons available.")
        return
    p = pair[(pair["experiment"] == e) & (pair["condition"].astype(str) == c) & (pair["metric"] == metric)].copy()
    if p.empty:
        st.info("No comparisons for this selection.")
        return
    p["comparison"] = p["group_1"] + " vs " + p["group_2"]
    show = p[["comparison", "mean_1", "mean_2", "mean_diff", "welch_t", "welch_p", "welch_p_holm",
              "mannwhitney_p_holm", "hedges_g", "effect_size_label", "cliffs_delta", "verdict", "note"]]

    def color(v):
        return ("background-color: #d9f2dd" if v == "significant" else
                "background-color: #f2f2f2" if v == "not significant" else "")
    st.dataframe(show.style.format(precision=4).map(color, subset=["verdict"]), hide_index=True, width="stretch")
    sig = p[p["significant"]]
    if len(sig):
        for _, r in sig.iterrows():
            better = r["group_1"] if r["mean_diff"] > 0 else r["group_2"]
            st.markdown(f"- **Significant:** {r['comparison']} — higher {METRIC_LABELS.get(metric, metric).lower()} "
                        f"for **{better}** (Δ = {r['mean_diff']:.3f}, Hedges g = {r['hedges_g']:.2f}, "
                        f"{r['effect_size_label']}; Holm p = {r['welch_p_holm']:.4g}).")
    else:
        st.markdown("- **No pairwise difference is statistically significant** for this metric and condition "
                    "after Holm correction.")
    with st.expander("All significant results across experiments"):
        allsig = pair[pair["significant"]][["experiment", "condition", "metric", "group_1", "group_2", "mean_diff",
                                            "hedges_g", "welch_p_holm"]]
        st.dataframe(allsig, hide_index=True, width="stretch")


# ------------------------------------------------------------------ page 7
def _zip(files: list[tuple[Path, str]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for path, arc in files:
            if path.exists():
                z.write(path, arc)
    return buf.getvalue()


def page_export(exp: Experiment | None) -> None:
    st.title("Export research results")
    if exp is None:
        st.info("No experiment selected.")
        return
    measured_note(exp)
    R = exp.results_dir
    st.subheader("Datasets (CSV)")
    csvs = sorted(R.glob("*.csv")) if R.exists() else []
    if csvs:
        cols = st.columns(3)
        for i, p in enumerate(csvs):
            cols[i % 3].download_button(p.name, p.read_bytes(), p.name, "text/csv", key=f"csv_{p.name}")
        st.download_button("All CSV datasets (.zip)", _zip([(p, p.name) for p in csvs]),
                           f"{exp.dir.name}_datasets.zip", "application/zip", type="primary")
    else:
        st.caption("No result datasets yet.")

    st.subheader("Configuration and reproducibility")
    c1, c2, c3 = st.columns(3)
    c1.download_button("config.json", (exp.dir / "config.json").read_bytes(), "config.json", "application/json")
    if (exp.dir / "reproducibility.json").exists():
        c2.download_button("reproducibility.json", (exp.dir / "reproducibility.json").read_bytes(),
                           "reproducibility.json", "application/json")
    c3.download_button("Held-out map sets (.zip)",
                       _zip([(p, f"test_sets/{p.name}") for p in exp.test_dir.glob("*.json")]),
                       f"{exp.dir.name}_test_sets.zip", "application/zip")
    with st.expander("Reproduce this experiment"):
        st.code(f"python experiment_manager.py run --config {exp.dir.name}/config.json --exp-dir experiments/<new_dir>\n"
                f"# or re-evaluate / re-analyse the saved models:\n"
                f"python experiment_manager.py evaluate --exp-dir experiments/{exp.dir.name}", language="bash")
        if (exp.dir / "reproducibility.json").exists():
            st.json(json.loads((exp.dir / "reproducibility.json").read_text()), expanded=False)

    st.subheader("Figures (PNG and PDF)")
    res = get_results(exp)
    if "seed_summary" in res:
        if st.button("Render all figures"):
            with st.spinner("Rendering…"):
                figs = standard_figures(res, exp.config)
                for k, f in figs.items():
                    save_figure(f, exp.figures_dir / k)
                    plt.close(f)
            st.success(f"Saved {len(figs)} figures to `figures/`.")
        figs_files = sorted(exp.figures_dir.glob("*.png")) + sorted(exp.figures_dir.glob("*.pdf"))
        if figs_files:
            st.download_button(f"All figures ({len(figs_files)} files, .zip)", _zip([(p, p.name) for p in figs_files]),
                               f"{exp.dir.name}_figures.zip", "application/zip")
    else:
        st.caption("Figures require evaluated results.")

    st.subheader("Experiment summary")
    if (R / "summary.md").exists():
        st.download_button("summary.md", (R / "summary.md").read_bytes(), "summary.md", "text/markdown")
    else:
        st.caption("Generated after analysis.")

    st.subheader("Model checkpoints")
    runs = exp.all_run_dirs()
    if runs:
        files = []
        for r in runs:
            for name in ("model_final.zip", "model_best_val.zip", "run_summary.json"):
                files.append((r / name, f"{r.name}/{name}"))
        if st.button("Prepare checkpoint archive"):
            st.session_state["ckpt_zip"] = _zip(files)
        if "ckpt_zip" in st.session_state:
            st.download_button(f"Model checkpoints ({len(runs)} runs, .zip)", st.session_state["ckpt_zip"],
                               f"{exp.dir.name}_models.zip", "application/zip")
    else:
        st.caption("No trained models yet.")


# ------------------------------------------------------------------ main
def main() -> None:
    st.sidebar.markdown("## Beyond Training Rewards")
    st.sidebar.caption("PPO generalization in procedurally generated grid worlds")
    page = st.sidebar.radio("Page", PAGES, label_visibility="collapsed")
    exp = select_experiment()
    {
        PAGES[0]: page_overview, PAGES[1]: page_simulator, PAGES[2]: page_training, PAGES[3]: page_testing,
        PAGES[4]: page_results, PAGES[5]: page_stats, PAGES[6]: page_export,
    }[page](exp)


main()
