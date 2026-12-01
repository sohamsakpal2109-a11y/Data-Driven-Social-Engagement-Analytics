"""Module 7 - Trend Forecasting.
Finds "relatable struggles" that are rising but not yet mainstream.
Method: damped Holt (level+trend) forecast + recent-growth ratio + slope per keyword.
Data: simulated by default; live Google Trends via `pip install pytrends` and --live-trends (free, unofficial, rate-limited).
"""
import numpy as np
import pandas as pd
import config


def fetch_google_trends(keywords=None, weeks: int = 26) -> pd.DataFrame:
    from pytrends.request import TrendReq
    kws = list(keywords or config.TREND_KEYWORDS)
    py, frames = TrendReq(hl="en-US", tz=330), []
    for i in range(0, len(kws), 5):  # API allows 5 keywords per request
        py.build_payload(kws[i:i + 5], timeframe="today 12-m")
        df = py.interest_over_time().drop(columns="isPartial", errors="ignore")
        frames.append(df.tail(weeks))
    wide = pd.concat(frames, axis=1)
    long = wide.reset_index().melt(id_vars="date", var_name="keyword", value_name="interest")
    long = long.rename(columns={"date": "week_start"})
    long["topic"] = long["keyword"].map(config.TREND_KEYWORDS).fillna("Other")
    long["source"] = "google_trends"
    return long


def holt_forecast(y, h: int = 4, alpha: float = 0.5, beta: float = 0.3, phi: float = 0.9):
    y = np.asarray(y, float)
    level, trend = y[0], y[1] - y[0]
    for obs in y[1:]:
        prev = level
        level = alpha * obs + (1 - alpha) * (prev + phi * trend)
        trend = beta * (level - prev) + (1 - beta) * phi * trend
    return np.clip([level + sum(phi ** k for k in range(1, i + 1)) * trend for i in range(1, h + 1)], 0, 100)


def analyze_trends(trends: pd.DataFrame, horizon: int = 4, mainstream_level: float = 60):
    rows, fc_rows = [], []
    for kw, g in trends.sort_values("week_start").groupby("keyword"):
        y = g["interest"].to_numpy()
        last4, prev4 = y[-4:].mean(), y[-8:-4].mean() if len(y) >= 8 else y[:-4].mean()
        growth = (last4 - prev4) / max(prev4, 1) * 100
        slope = np.polyfit(np.arange(min(8, len(y))), y[-8:], 1)[0]
        fc = holt_forecast(y, horizon)
        status = ("Emerging (act now)" if growth > 15 and slope > 0 and last4 < mainstream_level else
                  "Rising (mainstream)" if growth > 15 and slope > 0 else
                  "Declining" if growth < -10 else "Stable")
        rows.append(dict(keyword=kw, topic=g["topic"].iloc[0], current_interest=last4, growth_pct=growth,
                         weekly_slope=slope, forecast_4w=fc[-1], status=status))
        last = g["week_start"].max()
        for i, v in enumerate(fc, 1):
            fc_rows.append(dict(keyword=kw, week_start=last + pd.Timedelta(weeks=i), interest=float(v), kind="forecast"))
    return pd.DataFrame(rows).sort_values("growth_pct", ascending=False).reset_index(drop=True), pd.DataFrame(fc_rows)


def topic_momentum(analysis: pd.DataFrame) -> dict:
    """Mean growth % of each topic's trend keywords - used to nudge the recommender."""
    return analysis.groupby("topic")["growth_pct"].mean().to_dict()
