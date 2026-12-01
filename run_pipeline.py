"""One-command pipeline:  python run_pipeline.py [--source demo|instagram|youtube|csv]"""
import argparse
import pandas as pd
import config
from src import db, data_generator, collector, sentiment, virality, ab_testing, recommender, trends, report, evaluate_nlp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["demo", "instagram", "youtube", "csv"], default="demo")
    ap.add_argument("--n-posts", type=int, default=120, help="demo posts to generate")
    ap.add_argument("--posts", help="posts CSV (source=csv)")
    ap.add_argument("--comments", help="comments CSV (source=csv)")
    ap.add_argument("--live-trends", action="store_true", help="use Google Trends via pytrends")
    a = ap.parse_args()

    print(f"[1/7] Collecting data (source={a.source})")
    if a.source == "demo":
        posts, comments = data_generator.generate(a.n_posts)
        from src.utils import normalize_posts
        posts = normalize_posts(posts)
    elif a.source == "instagram":
        posts, comments = collector.fetch_instagram()
    elif a.source == "youtube":
        posts, comments = collector.fetch_youtube()
    else:
        posts, comments = collector.load_csv(a.posts, a.comments)

    n0 = len(posts)
    posts = posts.drop_duplicates("post_id").reset_index(drop=True)
    comments = comments.drop_duplicates("comment_id") if "comment_id" in comments else comments
    quality = pd.DataFrame([
        ("Posts loaded", n0), ("Duplicate posts removed", n0 - len(posts)), ("Comments loaded", len(comments)),
        ("Posts with 0 shares & 0 saves", int(((posts["shares"] == 0) & (posts["saves"] == 0)).sum())),
        ("Posts with unknown hook type", int((posts["hook"] == "Unknown").sum())),
        ("Date range (days)", int((posts["posted_at"].max() - posts["posted_at"].min()).days)),
    ], columns=["check", "value"])

    print("[2/7] NLP sentiment tagging + evaluation")
    nlp_metrics, nlp_conf, nlp_errors = evaluate_nlp.evaluate()
    tagged = sentiment.tag_comments(comments)
    posts = sentiment.aggregate_to_posts(posts, tagged)

    print("[3/7] Viral coefficient")
    posts = virality.compute_viral_coefficient(posts)
    topics, topic_test = virality.topic_summary(posts)
    growth = virality.growth_correlation(posts)

    print("[4/7] A/B testing")
    ab = ab_testing.run_all(posts)

    print("[5/7] Trend forecasting")
    tr = data_generator.generate_trends()
    if a.live_trends:
        try:
            tr = trends.fetch_google_trends()
        except Exception as e:
            print("   live trends failed, using simulated data:", e)
    trend_an, trend_fc = trends.analyze_trends(tr)

    print("[6/7] Recommender")
    recs, model_info, importance = recommender.recommend(posts, trends.topic_momentum(trend_an))

    print("[7/7] Saving database tables, CSV exports and strategy report")
    tables = {"posts": posts, "comments": tagged, "topic_summary": topics, "ab_results": ab,
              "recommendations": recs, "trends": tr, "trend_analysis": trend_an, "trend_forecast": trend_fc,
              "feature_importance": importance, "data_quality": quality,
              "nlp_metrics": nlp_metrics, "nlp_confusion": nlp_conf, "nlp_errors": nlp_errors}
    for name, df in tables.items():
        db.write_table(df, name)
        df.to_csv(config.DATA_DIR / f"{name}.csv", index=False)
    # Deliverable names
    posts.to_csv(config.DATA_DIR / "structured_dataset_posts.csv", index=False)
    tagged.to_csv(config.DATA_DIR / "structured_dataset_comments.csv", index=False)
    report.build_report(posts, topics, topic_test, growth, ab, recs, model_info, trend_an, tagged)

    print("\nDone. Top topics:\n", topics[["topic", "mean_vc"]].head(3).to_string(index=False))
    print("Significant A/B findings:", int(ab["significant"].sum()) if len(ab) else 0)
    print(f"NLP accuracy (rule-based): {nlp_metrics.iloc[0]['accuracy']:.1%} | F1 {nlp_metrics.iloc[0]['f1']:.2f}")
    print(f"Recommender CV R2: {model_info['cv_r2']:.2f}")
    print("Report -> reports/strategy_report.md | Dashboard -> streamlit run app/dashboard.py")


if __name__ == "__main__":
    main()
