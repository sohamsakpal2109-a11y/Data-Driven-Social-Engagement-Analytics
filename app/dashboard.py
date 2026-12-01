"""Module 6 - Growth Visualization Dashboard.   Run:  streamlit run app/dashboard.py"""
import itertools
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from src import ab_testing, db, sentiment
from style import CSS, PALETTE, SEQ, style_fig

st.set_page_config(page_title="Social Engagement Analytics", page_icon="📈", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

# ---------- version-robust helpers ----------
try:
    STRETCH = tuple(int(x) for x in st.__version__.split(".")[:2]) >= (1, 49)
except Exception:
    STRETCH = False
_ids = itertools.count()


def pchart(fig, h=380, legend=True):
    style_fig(fig, h, legend)
    kw = {"width": "stretch"} if STRETCH else {"use_container_width": True}
    st.plotly_chart(fig, key=f"c{next(_ids)}", config={"displayModeBar": False}, **kw)


def table(df, **cfg):
    kw = {"width": "stretch"} if STRETCH else {"use_container_width": True}
    st.dataframe(df, hide_index=True, column_config=cfg or None, **kw)


def section(title, sub=""):
    st.markdown(f'<div class="sec">{title}</div><div class="sub">{sub}</div>', unsafe_allow_html=True)


def kpi(col, label, value, delta=None, unit="%"):
    if delta is None or np.isnan(delta):
        d = '<span class="flat">— no prior period</span>'
    else:
        cls, arrow = ("up", "▲") if delta > 0.5 else ("down", "▼") if delta < -0.5 else ("flat", "■")
        d = f'<span class="{cls}">{arrow} {abs(delta):.1f}{unit} vs previous 4 weeks</span>'
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div><div class="d">{d}</div></div>',
                 unsafe_allow_html=True)


def window_delta(df, fn, days=28):
    if df.empty:
        return None
    end = df["posted_at"].max()
    cur = df[df["posted_at"] > end - pd.Timedelta(days=days)]
    prev = df[(df["posted_at"] <= end - pd.Timedelta(days=days)) & (df["posted_at"] > end - pd.Timedelta(days=2 * days))]
    if len(cur) < 3 or len(prev) < 3:
        return None
    a, b = fn(cur), fn(prev)
    return (a / b - 1) * 100 if b else None


@st.cache_data(ttl=300)
def load(name):
    return db.read_table(name)


if not db.table_exists("posts"):
    st.markdown('<div class="hero"><h1>No data yet</h1><p>Run <code>python run_pipeline.py</code> in the project folder, '
                'then refresh this page.</p></div>', unsafe_allow_html=True)
    st.stop()

posts, comments = load("posts"), load("comments")
ab, recs = load("ab_results"), load("recommendations")
ab["significant"] = ab["significant"].astype(bool)  # SQLite stores booleans as 0/1
trend_an, trends_df, fc = load("trend_analysis"), load("trends"), load("trend_forecast")

# ---------- sidebar ----------
with st.sidebar:
    st.markdown("### 🎛️ Filters")
    d0, d1 = posts["posted_at"].min().date(), posts["posted_at"].max().date()
    rng = st.date_input("Date range", (d0, d1), min_value=d0, max_value=d1)
    all_topics = sorted(posts["topic"].unique())
    sel_topics = st.multiselect("Struggle topics", all_topics, default=all_topics)
    sel_fmt = st.multiselect("Format", sorted(posts["format"].unique()), default=sorted(posts["format"].unique()))
    sel_hook = st.multiselect("Hook", sorted(posts["hook"].unique()), default=sorted(posts["hook"].unique()))
    st.markdown("---")
    st.caption(f"Source: **{posts['platform'].iloc[0]}** · {len(posts)} posts · {len(comments)} comments")
    st.caption("")

lo, hi = (rng[0], rng[1]) if isinstance(rng, (tuple, list)) and len(rng) == 2 else (d0, d1)
mask = (posts["posted_at"].dt.date >= lo) & (posts["posted_at"].dt.date <= hi) & posts["topic"].isin(sel_topics) \
       & posts["format"].isin(sel_fmt) & posts["hook"].isin(sel_hook)
f = posts[mask].copy()
cm = comments[comments["post_id"].isin(set(f["post_id"]))]
if f.empty:
    st.warning("No posts match the current filters.")
    st.stop()

# ---------- hero + KPIs ----------
st.markdown(f"""<div class="hero"><h1>Social Engagement Intelligence</h1>
<p>Measuring emotion · quantifying relatability · optimising human connection with statistics, not intuition.</p>
<span class="tag">📅 {lo:%d %b %Y} → {hi:%d %b %Y}</span><span class="tag">🧠 NLP-tagged comments</span>
<span class="tag">🧪 FDR-corrected A/B tests</span><span class="tag">🔮 4-week trend forecast</span></div>""", unsafe_allow_html=True)

s2s = f["saves"].sum() / max(f["shares"].sum(), 1)
rel_pct = (cm["label"] == "Relatable").mean() * 100 if len(cm) else 0.0
c = st.columns(5)
kpi(c[0], "Posts analysed", f"{len(f)}", window_delta(f, lambda d: len(d)))
kpi(c[1], "Avg Viral Coefficient", f"{f['viral_coefficient'].mean():.1f}", window_delta(f, lambda d: d["viral_coefficient"].mean()))
kpi(c[2], "Save-to-Share ratio", f"{s2s:.2f}", window_delta(f, lambda d: d["saves"].sum() / max(d["shares"].sum(), 1)))
kpi(c[3], "Relatable comments", f"{rel_pct:.1f}%", window_delta(f, lambda d: d["relatable_pct"].mean()))
kpi(c[4], "Followers gained", f"{int(f['followers_gained'].sum()):,}", window_delta(f, lambda d: d["followers_gained"].sum()))

tabs = st.tabs(["🏠 Overview", "🚀 Virality & Growth", "💬 Sentiment (NLP)", "🧪 Experiments", "🎯 Strategy", "🔮 Trends", "🗂️ Data & Model Quality"])

# ============ OVERVIEW ============
with tabs[0]:
    tv = f.groupby("topic")["viral_coefficient"].mean().sort_values(ascending=False)
    best_slot = f.groupby("time_slot")["viral_coefficient"].mean().idxmax()
    best_hook = f.groupby("hook")["viral_coefficient"].mean().idxmax()
    best_fmt = f.groupby("format")["viral_coefficient"].mean().idxmax()
    emerging = trend_an[trend_an["status"].str.startswith("Emerging")]
    section("💡 Auto-generated insights", "Computed live from your current filters.")
    st.markdown(f'<div class="insight"><b>{tv.index[0]}</b> is your strongest topic (Viral Coefficient {tv.iloc[0]:.1f}, '
                f'{(tv.iloc[0] / tv.mean() - 1) * 100:+.0f}% vs the average topic); <b>{tv.index[-1]}</b> trails at {tv.iloc[-1]:.1f}.</div>'
                f'<div class="insight">Best combination so far: <b>{best_fmt}</b> videos with <b>{best_hook}</b> hooks, posted in the <b>{best_slot.lower()}</b>.</div>'
                f'<div class="insight">{rel_pct:.0f}% of comments show <b>problem awareness</b> – the audience is telling you they feel understood.</div>'
                + (f'<div class="insight">🔥 Emerging struggle to cover now: <b>{emerging.iloc[0]["keyword"]}</b> '
                   f'(+{emerging.iloc[0]["growth_pct"]:.0f}% interest in 4 weeks, not yet mainstream).</div>' if len(emerging) else ""),
                unsafe_allow_html=True)

    a, b = st.columns([3, 2])
    with a:
        section("Virality over time", "Each dot is a post; the line is a 7-post rolling average.")
        g = f.sort_values("posted_at")
        fig = px.scatter(g, x="posted_at", y="viral_coefficient", color="topic",
                         hover_data=["format", "hook", "caption_style", "views"], opacity=.75)
        fig.add_trace(go.Scatter(x=g["posted_at"], y=g["viral_coefficient"].rolling(7, min_periods=1).mean(),
                                 mode="lines", name="7-post average", line=dict(color="#F8FAFC", width=3)))
        pchart(fig, 400)
    with b:
        section("Topic leaderboard", "Mean Viral Coefficient")
        t = tv.sort_values().reset_index()
        t.columns = ["topic", "vc"]
        fig = px.bar(t, x="vc", y="topic", orientation="h", color="vc", color_continuous_scale=SEQ, text=t["vc"].round(1))
        fig.update_coloraxes(showscale=False)
        fig.update_traces(textposition="outside", cliponaxis=False)
        pchart(fig, 400, False)

    a, b = st.columns(2)
    with a:
        section("When to post × what to talk about", "Mean Viral Coefficient by topic and time slot.")
        hm = f.pivot_table(index="topic", columns="time_slot", values="viral_coefficient", aggfunc="mean")
        hm = hm.reindex(columns=[x for x in ["Morning", "Afternoon", "Evening", "Night"] if x in hm.columns])
        fig = px.imshow(hm, text_auto=".0f", aspect="auto", color_continuous_scale=SEQ)
        fig.update_coloraxes(showscale=False)
        pchart(fig, 360, False)
    with b:
        section("Where does virality come from?", "Share of the weighted score by action – shares & saves dominate.")
        w = config.WEIGHTS
        parts = {"Shares": w["shares"] * f["shares"].sum(), "Saves": w["saves"] * f["saves"].sum(),
                 "Comments": w["comments"] * f["comments_count"].sum(), "Likes": w["likes"] * f["likes"].sum()}
        fig = px.pie(names=list(parts), values=list(parts.values()), hole=.62, color_discrete_sequence=PALETTE)
        fig.update_traces(textinfo="label+percent", marker=dict(line=dict(color="#0B0F19", width=3)))
        pchart(fig, 360, False)

# ============ VIRALITY & GROWTH ============
with tabs[1]:
    ts = f.groupby("topic").agg(vc=("viral_coefficient", "mean"), followers=("followers_gained", "mean"),
                                posts=("post_id", "count"), rel=("relatable_pct", "mean")).reset_index()
    a, b = st.columns(2)
    with a:
        section("Struggle topics vs follower growth", "Bubble size = posts; colour = % relatable comments.")
        fig = px.scatter(ts, x="vc", y="followers", size="posts", color="rel", text="topic", size_max=42,
                         color_continuous_scale=SEQ, labels={"vc": "Avg Viral Coefficient", "followers": "Avg followers gained / post", "rel": "% relatable"})
        if len(ts) > 2:
            m, c0 = np.polyfit(ts["vc"], ts["followers"], 1)
            xs = np.linspace(ts["vc"].min(), ts["vc"].max(), 20)
            fig.add_trace(go.Scatter(x=xs, y=m * xs + c0, mode="lines", name="trend", line=dict(dash="dot", color="#94A3B8")))
        fig.update_traces(textposition="top center", selector=dict(mode="markers+text"))
        pchart(fig, 420, False)
    with b:
        section("Does virality convert into followers?", "Post-level relationship with trend line.")
        fig = px.scatter(f, x="viral_coefficient", y="followers_gained", color="topic", opacity=.8, hover_data=["format", "hook"])
        if len(f) > 3:
            m, c0 = np.polyfit(f["viral_coefficient"], f["followers_gained"], 1)
            xs = np.linspace(f["viral_coefficient"].min(), f["viral_coefficient"].max(), 20)
            fig.add_trace(go.Scatter(x=xs, y=m * xs + c0, mode="lines", name="linear fit", line=dict(color="#F8FAFC", width=3)))
            rho = f[["viral_coefficient", "followers_gained"]].corr(method="spearman").iloc[0, 1]
            fig.add_annotation(text=f"Spearman ρ = {rho:.2f}", xref="paper", yref="paper", x=.02, y=.98, showarrow=False,
                               font=dict(size=14, color="#67E8F9"))
        pchart(fig, 420)

    section("Save-to-Share ratio: when did users feel most understood?",
            "High saves-per-share + high relatable comments = people privately resonating. Peak week is highlighted.")
    wk = f.groupby("week").agg(saves=("saves", "sum"), shares=("shares", "sum"), rel=("relatable_pct", "mean")).reset_index()
    wk["s2s"] = wk["saves"] / wk["shares"].replace(0, np.nan)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=wk["week"], y=wk["rel"], name="% relatable comments", yaxis="y2", marker_color="rgba(139,92,246,.35)"))
    fig.add_trace(go.Scatter(x=wk["week"], y=wk["s2s"], name="Saves / Shares", mode="lines+markers",
                             line=dict(color="#22D3EE", width=3), marker=dict(size=7)))
    fig.update_layout(yaxis=dict(title="Saves / Shares"), yaxis2=dict(title="% relatable", overlaying="y", side="right", showgrid=False))
    if wk["rel"].notna().any():
        peak = wk.loc[wk["rel"].idxmax()]
        fig.add_annotation(x=peak["week"], y=peak["s2s"] if pd.notna(peak["s2s"]) else 0, text="⭐ most understood",
                           showarrow=True, arrowcolor="#F59E0B", font=dict(color="#F59E0B"), ay=-45)
    pchart(fig, 380)

    section("🏆 Top performing posts")
    top = f.sort_values("viral_coefficient", ascending=False).head(10)[
        ["posted_at", "topic", "format", "hook", "caption_style", "views", "shares", "saves", "relatable_pct", "viral_coefficient"]]
    table(top, posted_at=st.column_config.DatetimeColumn("Posted", format="DD MMM, HH:mm"),
          views=st.column_config.NumberColumn("Views", format="%d"),
          relatable_pct=st.column_config.ProgressColumn("% relatable", min_value=0, max_value=100, format="%.0f%%"),
          viral_coefficient=st.column_config.ProgressColumn("Viral Coefficient", min_value=0,
                                                            max_value=float(f["viral_coefficient"].max()), format="%.1f"))

# ============ SENTIMENT ============
with tabs[2]:
    a, b, c3 = st.columns([1.1, 1.6, 1.3])
    with a:
        section("Overall relatability")
        fig = go.Figure(go.Indicator(mode="gauge+number", value=rel_pct, number=dict(suffix="%", font=dict(size=42)),
                                     gauge=dict(axis=dict(range=[0, 100]), bar=dict(color="#8B5CF6"), bgcolor="rgba(255,255,255,.05)",
                                                steps=[dict(range=[0, 20], color="rgba(244,63,94,.25)"),
                                                       dict(range=[20, 40], color="rgba(245,158,11,.25)"),
                                                       dict(range=[40, 100], color="rgba(34,197,94,.25)")])))
        pchart(fig, 300, False)
    with b:
        section("Relatable share by topic")
        if len(cm):
            mix = cm.merge(f[["post_id", "topic"]], on="post_id").groupby("topic")["label"].apply(
                lambda s: (s == "Relatable").mean() * 100).sort_values().reset_index(name="pct")
            fig = px.bar(mix, x="pct", y="topic", orientation="h", color="pct", color_continuous_scale=SEQ, text=mix["pct"].round(0))
            fig.update_coloraxes(showscale=False)
            fig.update_traces(texttemplate="%{text}%", textposition="outside", cliponaxis=False)
            pchart(fig, 300, False)
    with c3:
        section("Which triggers fire?")
        if len(cm) and cm["trigger_hits"].notna().any():
            tf = sentiment.trigger_frequency(cm)
            fig = px.pie(tf, names="trigger", values="count", hole=.6, color_discrete_sequence=PALETTE)
            fig.update_traces(marker=dict(line=dict(color="#0B0F19", width=3)))
            pchart(fig, 300)

    a, b = st.columns(2)
    with a:
        section("Most relatable comments")
        table(cm.sort_values(["relatability_score", "like_count"], ascending=False).drop_duplicates("text").head(10)[
            ["text", "relatability_score", "trigger_hits"]],
            relatability_score=st.column_config.ProgressColumn("Score", min_value=0, max_value=1, format="%.2f"))
    with b:
        section("Words your audience uses when they feel understood")
        stop = set("the a an and or to of in is it this that i you my me for on so at be was are with have".split())
        words = Counter(w for t in cm[cm["label"] == "Relatable"]["text"] for w in re.findall(r"[a-z']+", str(t).lower())
                        if w not in stop and len(w) > 2)
        if words:
            wd = pd.DataFrame(words.most_common(12), columns=["word", "n"]).sort_values("n")
            fig = px.bar(wd, x="n", y="word", orientation="h", color_discrete_sequence=["#06B6D4"])
            pchart(fig, 340, False)

    section("🧠 Try the NLP model live", "Type any comment – the model tags it exactly like the pipeline does.")
    txt = st.text_input("Comment", "I thought I was the only one who felt this", label_visibility="collapsed")
    if txt:
        r = sentiment.analyze(txt)
        pill = "g" if r["label"] == "Relatable" else "b"
        st.markdown(f'<span class="pill {pill}">{r["label"].upper()}</span> &nbsp; relatability score <b>{r["relatability_score"]:.2f}</b> · '
                    f'polarity <b>{r["sentiment_polarity"]:+.2f}</b> · triggers: <b>{r["trigger_hits"] or "none"}</b>', unsafe_allow_html=True)

# ============ EXPERIMENTS ============
with tabs[3]:
    sig = ab[ab["significant"]]
    section("Verdicts", f"{len(sig)} of {len(ab)} comparisons survive Benjamini-Hochberg correction (α = {config.ALPHA}).")
    if len(sig):
        cols = st.columns(min(3, len(sig)))
        for i, (_, r) in enumerate(sig.head(6).iterrows()):
            with cols[i % len(cols)]:
                st.markdown(f'<div class="plan" style="min-height:120px"><span class="pill g">SIGNIFICANT</span>'
                            f'<div class="topic" style="font-size:1.05rem">{r["experiment"]}</div>'
                            f'<div class="meta">{r["metric"].replace("_", " ")}: <b>{r["verdict"]}</b></div>'
                            f'<div class="why">adj. p = {r["p_adj"]:.4f} · effect {r["effect_type"]} = {r["effect_size"]:.2f}</div></div>',
                            unsafe_allow_html=True)
    else:
        st.info("No factor is statistically significant yet – publish more posts before drawing conclusions.")

    a, b = st.columns([1.1, 1])
    with a:
        section("Effect sizes", "Bigger bar = bigger real-world difference (colour = statistically reliable?).")
        e = ab.assign(label=ab["experiment"].str.split(" ").str[0] + " · " + ab["metric"].str.replace("_", " "),
                      Reliable=np.where(ab["significant"], "Significant", "Not significant"))
        fig = px.bar(e.sort_values("effect_size"), x="effect_size", y="label", orientation="h", color="Reliable",
                     color_discrete_map={"Significant": "#22C55E", "Not significant": "#475569"})
        pchart(fig, 460)
    with b:
        section("Explore a comparison")
        var = st.selectbox("Variable", ["format", "hook", "caption_style", "time_slot", "topic"])
        met = st.selectbox("Metric", [m for m in ["viral_coefficient", "retention_rate", "followers_gained", "relatable_pct"] if m in f])
        fig = px.box(f[f[var] != "Unknown"], x=var, y=met, color=var, points="all")
        pchart(fig, 360, False)
    section("Full results")
    table(ab[["experiment", "metric", "groups", "test", "p_value", "p_adj", "effect_size", "effect_type", "verdict", "n"]],
          p_value=st.column_config.NumberColumn("p", format="%.4f"), p_adj=st.column_config.NumberColumn("p (adj.)", format="%.4f"),
          effect_size=st.column_config.NumberColumn("Effect", format="%.2f"))
    section("📐 Plan a real randomised test")
    d = st.slider("Smallest effect worth detecting (Cohen's d)", 0.2, 1.0, 0.5, 0.05)
    st.markdown(f'<div class="insight">You need about <b>{ab_testing.required_sample_size(d)} posts per variant</b> '
                f'({2 * ab_testing.required_sample_size(d)} total) for 80% power at α = {config.ALPHA}. '
                f'Historical comparisons are observational – confirm winners with randomised tests.</div>', unsafe_allow_html=True)

# ============ STRATEGY ============
with tabs[4]:
    section("🎯 Next week's content plan", "Balanced portfolio chosen by the model – each card shows the expected Viral Coefficient range (P10–P90).")
    cols = st.columns(3)
    for i, r in recs.iterrows():
        up = r["uplift_vs_history_pct"]
        with cols[i % 3]:
            st.markdown(f"""<div class="plan"><div class="day">#{int(r['priority'])} · {r['day']} · {pd.to_datetime(r['publish_at']):%d %b, %H:%M}</div>
<div class="topic">{r['topic']}</div>
<div class="meta"><span class="pill p">{r['format']} · {int(r['video_length_sec'])}s</span> <span class="pill b">{r['hook']} hook</span>
<span class="pill a">{r['caption_style']}</span> <span class="pill g">{r['time_slot']}</span></div>
<div class="vc">{r['pred_vc']:.1f} <span class="rng">expected VC · range {r['pred_low']:.0f}–{r['pred_high']:.0f} · {up:+.0f}% vs topic history</span></div>
<div class="why">💡 {r['rationale']}</div></div>""", unsafe_allow_html=True)
    a, b = st.columns([1.2, 1])
    with a:
        section("What the model says matters most")
        imp = load("feature_importance").sort_values("importance")
        fig = px.bar(imp, x="importance", y="feature", orientation="h", color="importance", color_continuous_scale=SEQ)
        fig.update_coloraxes(showscale=False)
        pchart(fig, 380, False)
    with b:
        section("Download")
        st.download_button("⬇️ Plan as CSV", recs.to_csv(index=False).encode(), "next_week_plan.csv", "text/csv")

# ============ TRENDS ============
with tabs[5]:
    section("🔮 Rising 'relatable struggles'", "Forecast = damped Holt trend. 'Emerging' = growing >15% in 4 weeks but not yet mainstream.")
    badge = {"Emerging (act now)": "🟢", "Rising (mainstream)": "🟡", "Declining": "🔴", "Stable": "⚪"}
    show = trend_an.assign(status=trend_an["status"].map(lambda s: f"{badge.get(s, '')} {s}"))
    table(show[["keyword", "topic", "status", "current_interest", "growth_pct", "forecast_4w"]],
          current_interest=st.column_config.ProgressColumn("Interest now", min_value=0, max_value=100, format="%.0f"),
          growth_pct=st.column_config.NumberColumn("4-wk growth %", format="%+.0f%%"),
          forecast_4w=st.column_config.ProgressColumn("Forecast (4w)", min_value=0, max_value=100, format="%.0f"))
    top_kw = trend_an.head(6)["keyword"].tolist()
    hist = trends_df[trends_df["keyword"].isin(top_kw)][["week_start", "keyword", "interest"]].assign(kind="actual")
    fc6 = fc[fc["keyword"].isin(top_kw)][["week_start", "keyword", "interest", "kind"]]
    fig = px.line(pd.concat([hist, fc6]), x="week_start", y="interest", color="kind", facet_col="keyword", facet_col_wrap=3,
                  line_dash="kind", color_discrete_map={"actual": "#22D3EE", "forecast": "#F43F5E"})
    fig.for_each_annotation(lambda an: an.update(text=an.text.split("=")[-1]))
    fig.update_xaxes(title=None, showticklabels=False)
    fig.update_yaxes(title=None)
    pchart(fig, 480)
    st.caption(f"Data source: {trends_df['source'].iloc[0]}  (use `--live-trends` for Google Trends)")

# ============ DATA & QUALITY ============
with tabs[6]:
    a, b = st.columns(2)
    with a:
        section("Data quality checks")
        table(load("data_quality"))
        section("Downloads")
        d1c, d2c, d3c = st.columns(3)
        d1c.download_button("⬇️ Posts", f.to_csv(index=False).encode(), "posts_clean.csv", "text/csv")
        d2c.download_button("⬇️ Comments", cm.to_csv(index=False).encode(), "comments_tagged.csv", "text/csv")
        rp = config.REPORT_DIR / "strategy_report.md"
        if rp.exists():
            d3c.download_button("⬇️ Report", rp.read_bytes(), "strategy_report.md", "text/markdown")
    with b:
        section("NLP model evaluation", "Measured on hand-labelled comments (see data/labeled_comments.csv).")
        if db.table_exists("nlp_metrics"):
            m = load("nlp_metrics")
            table(m[["model", "accuracy", "precision", "recall", "f1", "evaluation"]],
                  accuracy=st.column_config.ProgressColumn("Accuracy", min_value=0, max_value=1, format="%.2f"),
                  precision=st.column_config.NumberColumn("Precision", format="%.2f"),
                  recall=st.column_config.NumberColumn("Recall", format="%.2f"), f1=st.column_config.NumberColumn("F1", format="%.2f"))
            conf = load("nlp_confusion").set_index("actual")
            fig = px.imshow(conf.values, x=["Pred. Neutral", "Pred. Relatable"], y=["Actual Neutral", "Actual Relatable"],
                            text_auto=True, color_continuous_scale=SEQ)
            fig.update_coloraxes(showscale=False)
            pchart(fig, 280, False)
    if db.table_exists("nlp_errors"):
        with st.expander("Where the NLP model is wrong (transparency)"):
            table(load("nlp_errors"))
    rp = config.REPORT_DIR / "strategy_report.md"
    if rp.exists():
        with st.expander("📄 Full strategy report"):
            st.markdown(rp.read_text(encoding="utf-8"))
