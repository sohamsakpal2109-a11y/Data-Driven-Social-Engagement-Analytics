"""Deliverable 4 - Strategy Report (Markdown, auto-generated from the analysis results)."""
from datetime import date
import pandas as pd
import config


def md_table(df: pd.DataFrame, fmt: str = "{:.2f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def build_report(posts, topics, topic_test, growth, ab, recs, model_info, trend_an, tagged, path=None) -> str:
    top = topics.iloc[0]; low = topics.iloc[-1]
    sig = ab[ab["significant"]] if not ab.empty else ab
    rel_pct = (tagged["label"] == "Relatable").mean() * 100 if len(tagged) else 0
    emerging = trend_an[trend_an["status"].str.startswith("Emerging")]
    L = [f"# Strategy Report - Data-Driven Social Engagement Initiative", f"_Generated {date.today():%d %b %Y}_\n",
         "## 1. Executive summary",
         f"- **{len(posts)} posts** and **{len(tagged)} comments** analysed ({posts['posted_at'].min():%d %b} - {posts['posted_at'].max():%d %b %Y}).",
         f"- **Most connecting topic:** {top['topic']} (mean Viral Coefficient {top['mean_vc']:.2f}, 95% CI {top['ci_low']:.2f}-{top['ci_high']:.2f}). "
         f"**Weakest:** {low['topic']} ({low['mean_vc']:.2f}).",
         f"- Topics differ significantly: Kruskal-Wallis H={topic_test['kruskal_H']:.1f}, p={topic_test['p_value']:.4g}.",
         f"- **{rel_pct:.1f}%** of comments are tagged *Relatable* (problem-awareness validated).",
         f"- Virality -> follower growth: Spearman rho={growth['spearman_rho']:.2f} (p={growth['p_value']:.3g}).",
         f"- {len(sig)} statistically significant A/B findings (FDR-corrected, alpha={config.ALPHA}).\n",
         "## 2. Topic ranking (Virality Prediction Engine)", md_table(topics[["topic", "posts", "mean_vc", "ci_low", "ci_high", "save_to_share", "avg_followers_gained", "relatable_pct"]]), "",
         "## 3. What drives engagement (A/B tests)"]
    L.append(md_table(sig[["experiment", "metric", "groups", "test", "p_adj", "effect_size", "verdict"]], "{:.4f}")
             if len(sig) else "No factor reached significance - gather more data or run randomised tests.")
    L += ["", "## 4. Next week's plan (Recommender)", f"Model cross-validated R2 = {model_info['cv_r2']:.2f}.",
          md_table(recs[["priority", "day", "topic", "format", "video_length_sec", "hook", "caption_style", "time_slot", "pred_vc", "uplift_vs_history_pct"]]), "",
          "## 5. Emerging relatable struggles (Trend Forecasting)",
          md_table(emerging[["keyword", "topic", "current_interest", "growth_pct", "forecast_4w"]]) if len(emerging) else "None flagged this period.", "",
          "## 6. Method & limitations",
          "- Viral Coefficient = 100 x (5*shares + 4*saves + 2*comments + 0.5*likes) / views x (0.5 + retention).",
          "- Relatability = linguistic triggers (identification, problem-awareness, need/save, share-intent, emotion) + polarity.",
          "- Historical A/B comparisons are observational: confirm winners with randomised tests (sample sizes in the dashboard).",
          "- If the demo dataset was used, all numbers are synthetic - rerun with real data before acting on them."]
    text = "\n".join(L)
    (path or config.REPORT_DIR / "strategy_report.md").write_text(text, encoding="utf-8")
    return text
