"""Module 4 - A/B Testing Framework.
Compares content variables on engagement metrics with the right test for the design:
 2 groups  -> Mann-Whitney U (primary) + Welch t-test, Cohen's d, bootstrap 95% CI of the mean difference
 3+ groups -> Kruskal-Wallis (primary) + one-way ANOVA, epsilon-squared effect size
p-values are corrected across all tests with Benjamini-Hochberg (FDR) to avoid false discoveries.
Historical data is quasi-experimental: use `required_sample_size` to plan true randomized tests.
"""
import numpy as np
import pandas as pd
from scipy import stats
import config

EXPERIMENTS = {"Format (Short vs Long)": "format", "Hook (Visual vs Text)": "hook",
               "Caption style": "caption_style", "Posting time": "time_slot"}
METRICS = ["viral_coefficient", "retention_rate", "followers_gained", "relatable_pct"]


def cohens_d(a, b) -> float:
    na, nb = len(a), len(b)
    s = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / s) if s > 0 else 0.0


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float); n = len(p)
    order = np.argsort(p); adj = np.empty(n)
    ranked = p[order] * n / (np.arange(n) + 1)
    adj[order] = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    return adj


def boot_diff_ci(a, b, n=2000, seed=config.SEED):
    rng = np.random.default_rng(seed)
    d = rng.choice(a, (n, len(a))).mean(1) - rng.choice(b, (n, len(b))).mean(1)
    return np.percentile(d, [2.5, 97.5])


def required_sample_size(effect_d: float, alpha: float = config.ALPHA, power: float = 0.8) -> int:
    """Posts needed PER GROUP to detect Cohen's d at given power (two-sided, normal approx.)."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return int(np.ceil(2 * ((za + zb) / max(abs(effect_d), 1e-6)) ** 2))


def run_all(posts: pd.DataFrame, min_n: int = 5) -> pd.DataFrame:
    rows = []
    for exp, col in EXPERIMENTS.items():
        for metric in [m for m in METRICS if m in posts.columns]:
            groups = {k: g[metric].dropna().to_numpy(float) for k, g in posts.groupby(col)
                      if k != "Unknown" and g[metric].notna().sum() >= min_n}
            if len(groups) < 2:
                continue
            means = {k: v.mean() for k, v in groups.items()}
            best = max(means, key=means.get)
            if len(groups) == 2:
                (ka, a), (kb, b) = groups.items()
                p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
                pt = stats.ttest_ind(a, b, equal_var=False).pvalue
                lo, hi = boot_diff_ci(a, b)
                rows.append(dict(experiment=exp, metric=metric, groups=f"{ka} vs {kb}", test="Mann-Whitney U",
                                 mean_diff=a.mean() - b.mean(), diff_ci=f"[{lo:.3f}, {hi:.3f}]", p_value=p,
                                 p_ttest=pt, effect_size=cohens_d(a, b), effect_type="Cohen's d", best_group=best,
                                 n=f"{len(a)}/{len(b)}"))
            else:
                vals = list(groups.values())
                h, p = stats.kruskal(*vals)
                pa = stats.f_oneway(*vals).pvalue
                n = sum(len(v) for v in vals)
                rows.append(dict(experiment=exp, metric=metric, groups=" / ".join(groups), test="Kruskal-Wallis",
                                 mean_diff=max(means.values()) - min(means.values()), diff_ci="n/a", p_value=p,
                                 p_ttest=pa, effect_size=float(h / (n - 1)), effect_type="epsilon-squared",
                                 best_group=best, n="/".join(str(len(v)) for v in vals)))
    res = pd.DataFrame(rows)
    if res.empty:
        return res
    res["p_adj"] = benjamini_hochberg(res["p_value"].to_numpy())
    res["significant"] = res["p_adj"] < config.ALPHA
    res["verdict"] = np.where(res["significant"], "Winner: " + res["best_group"], "No reliable difference")
    return res.sort_values("p_adj").reset_index(drop=True)
