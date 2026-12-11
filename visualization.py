"""Research figures (Matplotlib / Seaborn).

Conventions
-----------
* One categorical colour per agent, fixed across every figure (validated
  palette: A blue, B orange, C aqua); agents are also distinguished by marker
  shape and are named in legends/labels, so identity never relies on colour alone.
* Error bars / bands are 95 % t-confidence intervals across seeds (clipped to
  [0, 1] for bounded metrics such as success rate); individual
  seeds are shown as dots where useful.
* Every function returns a ``matplotlib.figure.Figure``; use :func:`save_figure`
  to export PNG and PDF.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from agents import AGENT_COLORS  # noqa: E402
from environment import GridMap  # noqa: E402
from metrics import METRIC_LABELS  # noqa: E402
from statistical_analysis import describe  # noqa: E402

AGENT_MARKERS = {"A": "o", "B": "s", "C": "^", "Random": "x"}
AGENT_NAMES = {"A": "A · Fixed", "B": "B · Procedural", "C": "C · Curriculum", "Random": "Random policy"}
COLORS = {**AGENT_COLORS, "Random": "#9c9c9c"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# Metrics bounded to [0, 1]: confidence intervals are clipped to that range when drawn.
BOUNDED = {"success_rate", "failure_rate", "path_efficiency", "val_success_rate", "val_auc", "final_val_success",
           "success", "val_path_efficiency"}


def set_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.labelsize": 10, "axes.edgecolor": "#bfbfbf",
        "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False, "lines.linewidth": 2,
        "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans",
    })


set_style()


def save_figure(fig: plt.Figure, path_stem: str | Path, formats: Sequence[str] = ("png", "pdf")) -> list[Path]:
    path_stem = Path(path_stem)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for fmt in formats:
        p = path_stem.with_suffix(f".{fmt}")
        try:
            fig.savefig(p, bbox_inches="tight", facecolor="white")
        except ImportError as err:
            # Matplotlib's vector PDF backend imports fontTools, whose compiled modules can fail to load
            # (e.g. Windows paths longer than 260 characters). Fall back to a 300-dpi raster PDF.
            if fmt != "pdf":
                raise
            import warnings
            from PIL import Image
            warnings.warn(f"Vector PDF unavailable ({err}); writing a raster PDF instead.")
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=300, bbox_inches="tight", facecolor="white")
            buf.seek(0)
            Image.open(buf).convert("RGB").save(p, "PDF", resolution=300)
        out.append(p)
    return out


def _agents(df: pd.DataFrame) -> list[str]:
    order = ["A", "B", "C", "Random"]
    return [a for a in order if a in set(df["agent"])]


# ----------------------------------------------------------------- grid maps
def plot_grid(grid: GridMap, trajectory: Optional[Sequence[tuple[int, int]]] = None, step: Optional[int] = None,
              ax: Optional[plt.Axes] = None, title: Optional[str] = None) -> plt.Figure:
    """Draw a map; optionally the agent's path up to ``step``."""
    if ax is None:
        size = max(3.2, 0.42 * max(grid.height, grid.width))
        fig, ax = plt.subplots(figsize=(size, size))
    else:
        fig = ax.figure
    ax.imshow(grid.obstacles.astype(int), cmap=ListedColormap(["#ffffff", "#4a4a4a"]), vmin=0, vmax=1)
    ax.set_xticks(np.arange(-0.5, grid.width, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, grid.height, 1), minor=True)
    ax.grid(which="minor", color="#d0d0d0", linewidth=0.6)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    sr, sc = grid.start
    gr, gc = grid.goal
    ax.add_patch(plt.Rectangle((sc - 0.5, sr - 0.5), 1, 1, color="#cce3fd"))
    ax.text(sc, sr, "S", ha="center", va="center", fontsize=10, weight="bold", color="#0f4a96")
    ax.add_patch(plt.Rectangle((gc - 0.5, gr - 0.5), 1, 1, color="#c9ecd0"))
    ax.text(gc, gr, "G", ha="center", va="center", fontsize=10, weight="bold", color="#006c10")
    if trajectory:
        k = len(trajectory) - 1 if step is None else int(np.clip(step, 0, len(trajectory) - 1))
        pts = np.array(trajectory[: k + 1])
        if len(pts) > 1:
            ax.plot(pts[:, 1], pts[:, 0], color="#f47230", linewidth=2, alpha=0.85, solid_capstyle="round")
        ar, ac = trajectory[k]
        ax.add_patch(plt.Circle((ac, ar), 0.32, color="#ec4647", zorder=5))
    ax.set_xlim(-0.5, grid.width - 0.5)
    ax.set_ylim(grid.height - 0.5, -0.5)
    ax.set_title(title or f"{grid.height}×{grid.width}, density {grid.density:.2f}, shortest path {grid.optimal_steps()}")
    legend = [Patch(color="#4a4a4a", label="Obstacle"), Patch(color="#cce3fd", label="Start (S)"),
              Patch(color="#c9ecd0", label="Target (G)")]
    if trajectory:
        legend.append(Patch(color="#ec4647", label="Agent"))
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=len(legend), fontsize=8)
    fig.tight_layout()
    return fig


def plot_map_gallery(maps: Sequence[GridMap], ncols: int = 4, titles: Optional[Sequence[str]] = None) -> plt.Figure:
    n = len(maps)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.6 * nrows), squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i < n:
            plot_grid(maps[i], ax=ax, title=titles[i] if titles else f"d={maps[i].density:.2f}, L*={maps[i].optimal_steps()}")
            ax.get_legend().remove()
            ax.title.set_fontsize(8)
        else:
            ax.axis("off")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------ learning curves
def _band(ax, df: pd.DataFrame, x: str, y: str, agent: str, label: str) -> None:
    rows = []
    for t, g in df.groupby(x):
        d = describe(g[y].to_numpy(float))
        rows.append((t, d["mean"], d["ci_low"], d["ci_high"], d["n"]))
    if not rows:
        return
    r = np.array(rows, dtype=float)
    if y in BOUNDED:
        r[:, 2:4] = np.clip(r[:, 2:4], 0.0, 1.0)
    ax.plot(r[:, 0], r[:, 1], color=COLORS[agent], label=label, marker=AGENT_MARKERS[agent],
            markersize=4, markevery=max(1, len(r) // 8))
    ok = np.isfinite(r[:, 2])
    ax.fill_between(r[ok, 0], r[ok, 2], r[ok, 3], color=COLORS[agent], alpha=0.15, linewidth=0)


def plot_learning_curves(curves: pd.DataFrame, y: str = "val_success_rate", ylabel: Optional[str] = None,
                         title: str = "Validation success during training (held-out validation maps)",
                         events: Optional[pd.DataFrame] = None) -> plt.Figure:
    """Mean ± 95 % CI across seeds of a per-timestep quantity."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for a in _agents(curves):
        d = curves[curves["agent"] == a]
        _band(ax, d, "timestep", y, a, f"{AGENT_NAMES[a]} (n={d['seed'].nunique()})")
    if events is not None and len(events):
        ev = events[(events["agent"] == "C") & events["from_level"].notna()]
        for t in ev.groupby("to_level")["timestep"].median():
            ax.axvline(t, color=COLORS["C"], linestyle=":", linewidth=1, alpha=0.7)
        if len(ev):
            ax.text(0.99, 0.12, "dotted lines: median curriculum level change (Agent C)", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=8, color=INK2)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel(ylabel or METRIC_LABELS.get(y, y))
    ax.set_title(title, loc="left")
    if "success" in y:
        ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def plot_training_metric(binned: pd.DataFrame, y: str, ylabel: str, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 4))
    for a in _agents(binned):
        d = binned[binned["agent"] == a]
        _band(ax, d, "timestep", y, a, AGENT_NAMES[a])
    ax.set_xlabel("Environment steps")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------ comparisons
def plot_metric_bars(seed_df: pd.DataFrame, metric: str, title: str, ylabel: Optional[str] = None,
                     baseline: Optional[float] = None) -> plt.Figure:
    """Bar = mean across seeds, whisker = 95 % CI, dots = individual seeds."""
    fig, ax = plt.subplots(figsize=(5.5, 4))
    agents = _agents(seed_df)
    for i, a in enumerate(agents):
        vals = seed_df.loc[seed_df["agent"] == a, metric].dropna().to_numpy(float)
        d = describe(vals)
        if metric in BOUNDED and np.isfinite(d["ci_low"]):
            d["ci_low"], d["ci_high"] = max(d["ci_low"], 0.0), min(d["ci_high"], 1.0)
        ax.bar(i, d["mean"], width=0.6, color=COLORS[a], alpha=0.9, edgecolor="white", linewidth=2)
        if np.isfinite(d["ci_low"]):
            ax.errorbar(i, d["mean"], yerr=[[d["mean"] - d["ci_low"]], [d["ci_high"] - d["mean"]]],
                        color=INK, capsize=4, linewidth=1.2)
        jitter = np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else np.zeros(len(vals))
        ax.scatter(i + np.asarray(jitter), vals, color="white", edgecolor=INK, s=22, zorder=4,
                   marker=AGENT_MARKERS[a], linewidth=0.8)
        if not np.isfinite(d["mean"]):
            ax.annotate("no data", (i, 0), xytext=(0, 4), textcoords="offset points", ha="center",
                        va="bottom", fontsize=8, color=INK2)
        if np.isfinite(d["mean"]):
            top = max(d["ci_high"] if np.isfinite(d["ci_high"]) else d["mean"], float(np.max(vals)))
            ax.annotate(f"{d['mean']:.2f}", (i, top), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9, color=INK)
    if baseline is not None and np.isfinite(baseline):
        ax.axhline(baseline, color=INK2, linestyle="--", linewidth=1)
        ax.text(-0.45, baseline, "random policy", va="bottom", ha="left", fontsize=8, color=INK2)
    ax.axhline(0, color="#bfbfbf", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.set_xticks(range(len(agents)), [AGENT_NAMES[a] for a in agents])
    ax.set_ylabel(ylabel or METRIC_LABELS.get(metric, metric))
    ax.set_title(title, loc="left")
    if metric in BOUNDED:
        ax.set_ylim(0, 1.08)
    fig.tight_layout()
    return fig


def plot_shift_curve(seed_df: pd.DataFrame, experiment: str, metric: str = "success_rate",
                     xlabel: str = "", title: str = "", train_range: Optional[tuple[float, float]] = None,
                     baseline: Optional[pd.DataFrame] = None) -> plt.Figure:
    """Performance as a function of a shifted environment parameter (mean ± 95 % CI)."""
    d = seed_df[seed_df["experiment"] == experiment].copy()
    d["x"] = d["condition"].astype(float)
    fig, ax = plt.subplots(figsize=(7, 4))
    if train_range is not None:
        lo, hi = train_range
        if hi > lo:
            ax.axvspan(lo, hi, color="#efefef", zorder=0)
        else:
            ax.axvline(lo, color="#cfcfcf", linewidth=6, zorder=0)
        ax.text(lo, 1.0, " training range", transform=ax.get_xaxis_transform(), fontsize=8, color=INK2, va="top")
    for a in _agents(d):
        _band(ax, d[d["agent"] == a], "x", metric, a, AGENT_NAMES[a])
    if baseline is not None and len(baseline):
        b = baseline[baseline["experiment"] == experiment].copy()
        b["x"] = b["condition"].astype(float)
        b = b.groupby("x")[metric].mean()
        ax.plot(b.index, b.values, color=COLORS["Random"], linestyle="--", marker="x", label=AGENT_NAMES["Random"])
    ax.set_xticks(sorted(d["x"].unique()))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(METRIC_LABELS.get(metric, metric))
    if metric in ("success_rate", "failure_rate", "path_efficiency"):
        ax.set_ylim(-0.02, 1.02)
    ax.set_title(title, loc="left")
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plot_gap(gap: pd.DataFrame, col: str = "gap_reward") -> plt.Figure:
    title = ("Generalization gap G = R_train − R_test (reward)" if col == "gap_reward"
             else "Generalization gap (success rate, train − test)")
    return plot_metric_bars(gap, col, title, METRIC_LABELS.get(col, col))


def plot_seed_heatmap(seed_df: pd.DataFrame, metric: str = "success_rate") -> plt.Figure:
    """Per-seed values for every (experiment, condition) – shows run-to-run variability."""
    d = seed_df.copy()
    d["column"] = d["experiment"] + "\n" + d["condition"].astype(str)
    d["row"] = d["agent"].map(lambda a: a) + " · seed " + d["seed"].astype(str)
    order_cols = sorted(d["column"].unique(), key=lambda c: (c.split("\n")[0], _num(c.split("\n")[1])))
    piv = d.pivot_table(index="row", columns="column", values=metric)[order_cols]
    fig, ax = plt.subplots(figsize=(max(7, 0.85 * len(order_cols)), max(3, 0.32 * len(piv))))
    sns.heatmap(piv, annot=True, fmt=".2f", cmap=sns.light_palette("#1757ac", as_cmap=True),
                vmin=0, vmax=1 if "rate" in metric else None, cbar_kws={"label": METRIC_LABELS.get(metric, metric)},
                linewidths=1, linecolor="white", ax=ax, annot_kws={"fontsize": 7})
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(f"{METRIC_LABELS.get(metric, metric)} per seed", loc="left")
    plt.setp(ax.get_xticklabels(), fontsize=7)
    fig.tight_layout()
    return fig


def plot_seed_scatter(seed_df: pd.DataFrame, experiment: str, condition: str, metric: str = "success_rate") -> plt.Figure:
    d = seed_df[(seed_df["experiment"] == experiment) & (seed_df["condition"].astype(str) == str(condition))]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for a in _agents(d):
        g = d[d["agent"] == a]
        ax.scatter(g["seed"], g[metric], color=COLORS[a], marker=AGENT_MARKERS[a], s=60, label=AGENT_NAMES[a],
                   edgecolor="white", linewidth=1.5)
    ax.set_xlabel("Seed index")
    ax.set_ylabel(METRIC_LABELS.get(metric, metric))
    ax.set_title(f"{experiment} / {condition}: results by seed", loc="left")
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plot_episode_length_box(episodes: pd.DataFrame, experiment: str = "E2_iid") -> plt.Figure:
    d = episodes[(episodes["experiment"] == experiment) & (episodes["success"])]
    fig, ax = plt.subplots(figsize=(6, 4))
    agents = _agents(d) if len(d) else []
    if not agents:
        ax.text(0.5, 0.5, "No successful episodes", ha="center", va="center", transform=ax.transAxes)
        return fig
    d = d.assign(excess=d["steps"] - d["optimal_steps"])
    sns.boxplot(data=d, x="agent", y="excess", order=agents, hue="agent", hue_order=agents,
                palette={a: COLORS[a] for a in agents}, ax=ax, fliersize=2, linewidth=1, legend=False)
    ax.set_xticks(range(len(agents)), [AGENT_NAMES[a] for a in agents])
    ax.set_xlabel("")
    ax.set_ylabel("Steps beyond shortest path")
    ax.set_title(f"Excess episode length on successful {experiment} episodes", loc="left")
    fig.tight_layout()
    return fig


def plot_curriculum_progress(events: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ev = events[events["agent"] == "C"] if "agent" in events else events
    for s, g in ev.groupby("seed"):
        g = g.sort_values("timestep")
        ax.step(g["timestep"], g["to_level"], where="post", label=f"seed {s}", linewidth=1.5)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Curriculum level")
    ax.set_yticks(sorted(ev["to_level"].dropna().unique()))
    ax.set_title("Agent C curriculum progression", loc="left")
    ax.legend(loc="lower right", ncol=3, fontsize=8)
    fig.tight_layout()
    return fig


def _num(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        return float("inf")


# ------------------------------------------------------------ figure suite
def standard_figures(results: dict[str, pd.DataFrame], config: dict) -> dict[str, plt.Figure]:
    """Build every standard figure for which measured data exist (nothing is simulated)."""
    from metrics import per_seed_summary, smooth_training_curve
    figs: dict[str, plt.Figure] = {}
    seed_df = results.get("seed_summary")
    rnd = results.get("random_baseline_episodes")
    rnd_seed = None
    if rnd is not None and len(rnd):
        rnd_seed = per_seed_summary(rnd.assign(agent="Random", seed=0))
    if results.get("validation_curves") is not None:
        figs["E1_validation_success"] = plot_learning_curves(results["validation_curves"],
                                                             events=results.get("curriculum_events"))
        figs["E1_validation_reward"] = plot_learning_curves(results["validation_curves"], "val_mean_reward",
                                                            title="Validation reward during training")
    te = results.get("training_episodes")
    if te is not None and len(te):
        binned = smooth_training_curve(te, max(int(config["total_timesteps"]) // 30, 1))
        figs["E1_training_reward"] = plot_training_metric(binned, "reward", "Mean episode reward",
                                                          "Training reward (own training distribution)")
        figs["E1_training_success"] = plot_training_metric(binned, "success", "Success rate",
                                                           "Training success rate (own training distribution)")
        figs["E1_training_length"] = plot_training_metric(binned, "length", "Episode length",
                                                          "Training episode length")
    if results.get("curriculum_events") is not None and len(results["curriculum_events"]):
        figs["E1_curriculum"] = plot_curriculum_progress(results["curriculum_events"])
    if seed_df is not None and len(seed_df):
        iid = seed_df[seed_df["experiment"] == "E2_iid"]
        base = None
        if rnd_seed is not None:
            b = rnd_seed[rnd_seed["experiment"] == "E2_iid"]["success_rate"]
            base = float(b.mean()) if len(b) else None
        figs["E2_success"] = plot_metric_bars(iid, "success_rate", "E2: success on unseen maps (IID)", baseline=base)
        figs["E2_reward"] = plot_metric_bars(iid, "mean_reward", "E2: mean reward on unseen maps (IID)")
        figs["E2_steps_to_goal"] = plot_metric_bars(iid, "mean_steps_to_goal", "E2: mean steps to goal (successes)")
        tr = config["train_distribution"]
        figs["E3_density_shift"] = plot_shift_curve(seed_df, "E3_density", xlabel="Obstacle density",
                                                    title="E3: success under obstacle-density shift",
                                                    train_range=tuple(tr["density_range"]), baseline=rnd_seed)
        sizes = tr["sizes"]
        figs["E4_size_shift"] = plot_shift_curve(seed_df, "E4_size", xlabel="Grid side length",
                                                 title=f"E4: success on other grid sizes (max supported {config['environment']['max_grid_size']})",
                                                 train_range=(min(sizes), max(sizes)), baseline=rnd_seed)
        figs["E5_seed_heatmap"] = plot_seed_heatmap(seed_df)
    if results.get("generalization_gap") is not None and len(results["generalization_gap"]):
        figs["gap_reward"] = plot_gap(results["generalization_gap"], "gap_reward")
        figs["gap_success"] = plot_gap(results["generalization_gap"], "gap_success")
    if results.get("episodes") is not None and len(results["episodes"]):
        figs["E2_excess_length"] = plot_episode_length_box(results["episodes"])
    if results.get("sample_efficiency") is not None and len(results["sample_efficiency"]):
        se = results["sample_efficiency"]
        figs["E1_sample_efficiency_auc"] = plot_metric_bars(se, "val_auc", "E1: sample efficiency (normalized AUC of validation success)")
    return figs
