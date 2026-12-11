"""Statistical analysis across independent seeds.

* Descriptives: mean, SD, SEM and a two-sided 95 % t-confidence interval.
* Omnibus test across the three agents: one-way ANOVA (``f_oneway``)
  and the non-parametric Kruskal–Wallis H test.
* Pairwise comparisons: Welch's t-test (unequal variances) and Mann–Whitney U.
  P-values are Holm–Bonferroni corrected within each (experiment, condition,
  metric) family of three comparisons.
* Effect sizes: Hedges' g (bias-corrected standardized mean difference) and
  Cliff's delta (non-parametric dominance).

With few seeds (n = 5 per group) power is limited; non-significant results
must not be read as evidence of equivalence. Mann–Whitney with n = 5 vs 5 has a
minimum attainable two-sided p of about 0.008.
"""
from __future__ import annotations

import itertools
import warnings
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05


def describe(values: Sequence[float], confidence: float = 0.95) -> dict[str, float]:
    x = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    n = len(x)
    if n == 0:
        return {"n": 0, "mean": np.nan, "std": np.nan, "sem": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    mean = float(x.mean())
    if n < 2:
        return {"n": 1, "mean": mean, "std": np.nan, "sem": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    std = float(x.std(ddof=1))
    sem = std / np.sqrt(n)
    h = float(stats.t.ppf(0.5 + confidence / 2, n - 1) * sem)
    return {"n": n, "mean": mean, "std": std, "sem": sem, "ci_low": mean - h, "ci_high": mean + h}


def hedges_g(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp == 0:
        return np.nan if a.mean() == b.mean() else np.sign(a.mean() - b.mean()) * np.inf
    d = (a.mean() - b.mean()) / sp
    return float(d * (1 - 3 / (4 * (na + nb) - 9)))


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    diff = a[:, None] - b[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / diff.size)


def interpret_g(g: float) -> str:
    if not np.isfinite(g):
        return "undefined" if np.isnan(g) else "very large"
    a = abs(g)
    return "negligible" if a < 0.2 else "small" if a < 0.5 else "medium" if a < 0.8 else "large"


def holm(pvals: Iterable[float]) -> list[float]:
    p = np.asarray(list(pvals), dtype=float)
    out = np.full_like(p, np.nan)
    finite = np.where(np.isfinite(p))[0]
    if len(finite) == 0:
        return out.tolist()
    order = finite[np.argsort(p[finite])]
    m = len(order)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        out[idx] = running
    return out.tolist()


def _safe(test, *args, **kw):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # near-identical samples
            res = test(*args, **kw)
        return float(res.statistic), float(res.pvalue)
    except Exception:
        return np.nan, np.nan


def descriptive_table(seed_df: pd.DataFrame, metrics: Sequence[str], group_cols=("experiment", "condition", "agent")) -> pd.DataFrame:
    cols = [c for c in group_cols if c in seed_df.columns]
    rows = []
    for key, g in seed_df.groupby(cols, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        for m in metrics:
            if m in g:
                rows.append({**dict(zip(cols, key)), "metric": m, **describe(g[m].to_numpy(float))})
    return pd.DataFrame(rows)


def pairwise_comparisons(seed_df: pd.DataFrame, metrics: Sequence[str], group_col: str = "agent",
                         family_cols=("experiment", "condition"), alpha: float = ALPHA) -> pd.DataFrame:
    fam_cols = [c for c in family_cols if c in seed_df.columns]
    rows = []
    families = seed_df.groupby(fam_cols, sort=True) if fam_cols else [((), seed_df)]
    for fkey, fam in families:
        fkey = fkey if isinstance(fkey, tuple) else (fkey,)
        groups = sorted(fam[group_col].unique())
        for m in metrics:
            if m not in fam:
                continue
            fam_rows = []
            for g1, g2 in itertools.combinations(groups, 2):
                a = fam.loc[fam[group_col] == g1, m].dropna().to_numpy(float)
                b = fam.loc[fam[group_col] == g2, m].dropna().to_numpy(float)
                enough = len(a) >= 2 and len(b) >= 2
                constant = enough and np.ptp(np.concatenate([a, b])) == 0
                t_stat, t_p = (_safe(stats.ttest_ind, a, b, equal_var=False) if enough and not constant else (np.nan, np.nan))
                u_stat, u_p = (_safe(stats.mannwhitneyu, a, b, alternative="two-sided") if enough and not constant else (np.nan, np.nan))
                fam_rows.append({
                    **dict(zip(fam_cols, fkey)), "metric": m, "group_1": g1, "group_2": g2,
                    "n_1": len(a), "n_2": len(b),
                    "mean_1": float(a.mean()) if len(a) else np.nan, "mean_2": float(b.mean()) if len(b) else np.nan,
                    "mean_diff": float(a.mean() - b.mean()) if len(a) and len(b) else np.nan,
                    "welch_t": t_stat, "welch_p": t_p, "mannwhitney_U": u_stat, "mannwhitney_p": u_p,
                    "hedges_g": hedges_g(a, b), "cliffs_delta": cliffs_delta(a, b),
                    "note": "" if enough else "fewer than 2 seeds per group: test not performed",
                })
                if constant:
                    fam_rows[-1]["note"] = "identical constant values in both groups: no test possible"
            for key in ("welch_p", "mannwhitney_p"):
                adj = holm([r[key] for r in fam_rows])
                for r, p in zip(fam_rows, adj):
                    r[key + "_holm"] = p
            for r in fam_rows:
                r["effect_size_label"] = interpret_g(r["hedges_g"])
                p = r["welch_p_holm"]
                r["significant"] = bool(np.isfinite(p) and p < alpha)
                r["verdict"] = ("significant" if r["significant"] else
                                "not significant" if np.isfinite(p) else "not tested")
            rows.extend(fam_rows)
    return pd.DataFrame(rows)


def omnibus_tests(seed_df: pd.DataFrame, metrics: Sequence[str], group_col: str = "agent",
                  family_cols=("experiment", "condition"), alpha: float = ALPHA) -> pd.DataFrame:
    fam_cols = [c for c in family_cols if c in seed_df.columns]
    rows = []
    for fkey, fam in seed_df.groupby(fam_cols, sort=True):
        fkey = fkey if isinstance(fkey, tuple) else (fkey,)
        for m in metrics:
            if m not in fam:
                continue
            samples = [g[m].dropna().to_numpy(float) for _, g in fam.groupby(group_col)]
            ok = len(samples) >= 2 and all(len(s) >= 2 for s in samples) and np.ptp(np.concatenate(samples)) > 0
            f, fp = _safe(stats.f_oneway, *samples) if ok else (np.nan, np.nan)
            h, hp = _safe(stats.kruskal, *samples) if ok else (np.nan, np.nan)
            rows.append({**dict(zip(fam_cols, fkey)), "metric": m, "k_groups": len(samples),
                         "anova_F": f, "anova_p": fp, "kruskal_H": h, "kruskal_p": hp,
                         "significant_anova": bool(np.isfinite(fp) and fp < alpha)})
    return pd.DataFrame(rows)
