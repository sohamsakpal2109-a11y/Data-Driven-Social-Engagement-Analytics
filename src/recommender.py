"""Module 5 - Engagement Optimization Recommender (prescriptive analytics).
* Gradient boosting learns Viral Coefficient from topic / hook / caption style / time slot / length.
* Cross-validated residuals give an honest 80% expected range (P10-P90), not a single over-confident number.
* Every candidate (topic x format) is scored, then a balanced weekly portfolio is built
  (mix of Short + Long formats, distinct topics) instead of seven identical posts.
* Scores are nudged by external trend momentum from Module 7.
"""
import itertools
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_predict
import config
from src.utils import SLOTS, format_of

CAT = ["topic", "hook", "caption_style", "time_slot"]
SLOT_HOUR = {"Morning": 9, "Afternoon": 15, "Evening": 20, "Night": 23}
LENGTHS = [20, 30, 40, 60, 90, 110]


def _design(df, cols=None):
    X = pd.get_dummies(df[CAT])
    X["video_length_sec"] = df["video_length_sec"].to_numpy()
    return X if cols is None else X.reindex(columns=cols, fill_value=0)


def _rationale(r, d, topic_rank, n_topics):
    avg = d["viral_coefficient"].mean()
    hook = d[d["hook"] == r["hook"]]["viral_coefficient"].mean() / avg - 1
    slot = d[d["time_slot"] == r["time_slot"]]["viral_coefficient"].mean() / avg - 1
    return (f"Topic ranks #{topic_rank}/{n_topics}; {r['hook']} hooks {hook * 100:+.0f}% and "
            f"{r['time_slot'].lower()} posts {slot * 100:+.0f}% vs average")


def recommend(posts, momentum=None, top_n: int = 7):
    d = posts[posts["hook"] != "Unknown"].copy()
    X, y = _design(d), np.log1p(d["viral_coefficient"])
    base = dict(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=config.SEED)
    mean_m = GradientBoostingRegressor(**base)
    cv_pred = cross_val_predict(mean_m, X, y, cv=min(5, max(2, len(d) // 10)))
    cv_r2 = float(1 - ((y - cv_pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    sigma = float(np.std(y - cv_pred))
    mean_m.fit(X, y)
    importance = (pd.Series(mean_m.feature_importances_, X.columns).sort_values(ascending=False).head(10)
                  .rename_axis("feature").reset_index(name="importance"))

    g = pd.DataFrame(list(itertools.product(d["topic"].unique(), d["hook"].unique(), d["caption_style"].unique(),
                                            SLOTS, LENGTHS)), columns=CAT + ["video_length_sec"])
    Xg = _design(g, X.columns)
    log_pred = mean_m.predict(Xg)
    g["pred_vc"] = np.expm1(log_pred)
    g["pred_low"] = np.expm1(log_pred - 1.2816 * sigma)   # P10
    g["pred_high"] = np.expm1(log_pred + 1.2816 * sigma)  # P90
    g["format"] = g["video_length_sec"].map(format_of)
    mom = momentum or {}
    g["trend_boost_pct"] = g["topic"].map(lambda t: float(np.clip(mom.get(t, 0) / 100, -0.2, 0.3) * 50))
    g["score"] = g["pred_vc"] * (1 + g["trend_boost_pct"] / 100)

    best = g.loc[g.groupby(["topic", "format"])["score"].idxmax()]
    shorts = best[best["format"] == "Short"].sort_values("score", ascending=False)
    longs = best[best["format"] == "Long"].sort_values("score", ascending=False)
    n_long = max(1, top_n // 3) if len(longs) else 0
    pick_s = shorts.head(top_n - n_long)
    pick_l = longs[~longs["topic"].isin(pick_s["topic"])].head(n_long)
    plan = pd.concat([pick_s, pick_l])
    if len(plan) < top_n:  # top up with next best candidates
        rest = best.drop(plan.index).sort_values("score", ascending=False)
        plan = pd.concat([plan, rest.head(top_n - len(plan))])
    plan = plan.sort_values("score", ascending=False).reset_index(drop=True)

    hist = d.groupby("topic")["viral_coefficient"].mean()
    ranks = hist.rank(ascending=False).astype(int)
    plan["historical_avg_vc"] = plan["topic"].map(hist)
    plan["uplift_vs_history_pct"] = (plan["pred_vc"] / plan["historical_avg_vc"] - 1) * 100
    plan["rationale"] = [_rationale(r, d, ranks[r["topic"]], len(hist)) for _, r in plan.iterrows()]
    t0 = pd.Timestamp.today().normalize()
    monday = t0 + pd.Timedelta(days=(7 - t0.weekday()) % 7 or 7)
    plan["publish_at"] = [monday + pd.Timedelta(days=i, hours=SLOT_HOUR[s]) for i, s in enumerate(plan["time_slot"])]
    plan["day"] = plan["publish_at"].dt.day_name()
    plan.insert(0, "priority", range(1, len(plan) + 1))
    cols = ["priority", "day", "publish_at", "topic", "format", "video_length_sec", "hook", "caption_style", "time_slot",
            "pred_vc", "pred_low", "pred_high", "historical_avg_vc", "uplift_vs_history_pct", "trend_boost_pct", "rationale"]
    return plan[cols], {"cv_r2": cv_r2}, importance
