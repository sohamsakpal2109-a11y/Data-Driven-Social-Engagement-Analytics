"""Run with:  python -m pytest -q     (or)     python tests/test_core.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src import ab_testing, data_generator, sentiment, trends, virality, recommender
from src.utils import normalize_posts, time_slot, classify_topic


def _posts(n=80):
    p, c = data_generator.generate(n)
    p = normalize_posts(p)
    p = sentiment.aggregate_to_posts(p, sentiment.tag_comments(c))
    return virality.compute_viral_coefficient(p)


def test_sentiment_labels():
    assert sentiment.analyze("I thought I was the only one")["label"] == "Relatable"
    assert sentiment.analyze("Nice video")["label"] == "Neutral"
    assert sentiment.analyze("Not relatable at all")["label"] == "Neutral"   # negation guard
    assert sentiment.analyze("")["label"] == "Neutral"


def test_viral_coefficient_weights_shares_over_likes():
    base = dict(post_id="a", posted_at="2026-01-01 10:00", views=1000, retention_rate=0.5, comments_count=0)
    df = normalize_posts(pd.DataFrame([{**base, "post_id": "a", "shares": 50, "saves": 0, "likes": 0},
                                       {**base, "post_id": "b", "shares": 0, "saves": 0, "likes": 50}]))
    out = virality.compute_viral_coefficient(df).set_index("post_id")["viral_coefficient"]
    assert out["a"] > out["b"] * 5


def test_benjamini_hochberg_monotone_and_bounded():
    p = np.array([0.001, 0.01, 0.03, 0.5, 0.9])
    adj = ab_testing.benjamini_hochberg(p)
    assert (adj >= p).all() and (adj <= 1).all() and np.all(np.diff(adj) >= 0)


def test_sample_size_calculator():
    assert ab_testing.required_sample_size(0.5) == 63        # classic: d=0.5, power .8 -> ~64/group
    assert ab_testing.required_sample_size(0.2) > ab_testing.required_sample_size(0.8)


def test_ab_detects_planted_effects():
    res = ab_testing.run_all(_posts(160))
    row = res[(res.experiment.str.startswith("Format")) & (res.metric == "retention_rate")].iloc[0]
    assert row.significant and row.best_group == "Short"


def test_topic_ranking_matches_planted_truth():
    topics, test = virality.topic_summary(_posts(160))
    assert topics.iloc[0]["topic"] in ("Social Anxiety", "Loneliness", "Burnout")
    assert test["p_value"] < 0.001


def test_holt_forecast_continues_trend():
    fc = trends.holt_forecast(np.arange(10, 40, 2.0), 4)
    assert fc[-1] > fc[0] > 38 and fc.max() <= 100


def test_recommender_plan_is_balanced():
    plan, info, _ = recommender.recommend(_posts(160), top_n=7)
    assert len(plan) == 7 and plan["topic"].is_unique
    assert {"Short", "Long"} <= set(plan["format"])
    assert (plan["pred_low"] <= plan["pred_vc"]).all() and (plan["pred_vc"] <= plan["pred_high"]).all()


def test_helpers():
    assert time_slot(20) == "Evening" and time_slot(1) == "Night"
    assert classify_topic("my social battery is gone") == "Social Anxiety"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
