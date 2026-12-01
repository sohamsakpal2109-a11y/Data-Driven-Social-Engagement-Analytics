"""Module 2 - Virality Prediction Engine.

Viral Coefficient (VC) per post:
    VC = 100 * (5*shares + 4*saves + 2*comments + 0.5*likes) / views * (0.5 + retention_rate)
High-value actions (shares & saves) dominate passive likes; retention rewards content people watch through.
"""
import numpy as np
import pandas as pd
from scipy import stats
import config


def compute_viral_coefficient(posts: pd.DataFrame) -> pd.DataFrame:
    w = config.WEIGHTS
    p = posts.copy()
    weighted = w["shares"] * p["shares"] + w["saves"] * p["saves"] + w["comments"] * p["comments_count"] + w["likes"] * p["likes"]
    p["viral_coefficient"] = 100 * weighted / p["views"] * (0.5 + p["retention_rate"])
    p["save_to_share_ratio"] = p["saves"] / p["shares"].replace(0, np.nan)
    p["engagement_rate"] = 100 * (p["likes"] + p["comments_count"] + p["shares"] + p["saves"]) / p["views"]
    return p


def _boot_ci(x: np.ndarray, n: int = 2000, seed: int = config.SEED):
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def topic_summary(posts: pd.DataFrame):
    """Rank topics by mean VC with bootstrap CI, plus Kruskal-Wallis test that topics differ."""
    rows = []
    for topic, g in posts.groupby("topic"):
        x = g["viral_coefficient"].to_numpy()
        lo, hi = _boot_ci(x) if len(x) > 1 else (x[0], x[0])
        rows.append(dict(topic=topic, posts=len(g), mean_vc=x.mean(), ci_low=lo, ci_high=hi,
                         avg_shares=g["shares"].mean(), avg_saves=g["saves"].mean(),
                         save_to_share=g["saves"].sum() / max(g["shares"].sum(), 1),
                         avg_followers_gained=g["followers_gained"].mean(),
                         relatable_pct=g["relatable_pct"].mean() if "relatable_pct" in g else np.nan))
    summ = pd.DataFrame(rows).sort_values("mean_vc", ascending=False).reset_index(drop=True)
    groups = [g["viral_coefficient"].to_numpy() for _, g in posts.groupby("topic") if len(g) >= 3]
    test = {"kruskal_H": np.nan, "p_value": np.nan}
    if len(groups) >= 2:
        h, pv = stats.kruskal(*groups)
        test = {"kruskal_H": float(h), "p_value": float(pv)}
    return summ, test


def growth_correlation(posts: pd.DataFrame) -> dict:
    """Does virality translate into follower growth? (Spearman, robust to outliers)"""
    rho, pv = stats.spearmanr(posts["viral_coefficient"], posts["followers_gained"])
    return {"spearman_rho": float(rho), "p_value": float(pv)}
