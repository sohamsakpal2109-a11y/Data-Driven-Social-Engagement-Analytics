"""Shared helpers: feature derivation and schema normalisation."""
import re
import numpy as np
import pandas as pd
import config

POST_COLS = ["post_id", "platform", "caption", "topic", "hook", "caption_style",
             "video_length_sec", "posted_at", "views", "likes", "comments_count",
             "shares", "saves", "retention_rate", "followers_gained"]
SLOTS = ["Morning", "Afternoon", "Evening", "Night"]


def time_slot(hour: int) -> str:
    if 5 <= hour < 12:
        return "Morning"
    if 12 <= hour < 18:
        return "Afternoon"
    if 18 <= hour < 23:
        return "Evening"
    return "Night"


def format_of(seconds: float) -> str:
    return "Short" if seconds <= 45 else "Long"


def classify_topic(text: str) -> str:
    text = (text or "").lower()
    best, best_n = "Other", 0
    for topic, kws in config.TOPIC_KEYWORDS.items():
        n = sum(k in text for k in kws)
        if n > best_n:
            best, best_n = topic, n
    return best


def infer_caption_style(text: str) -> str:
    first = (text or "").strip().split("\n")[0]
    if "?" in first:
        return "Question"
    if re.search(r"(^|\s)(\d+[\.\)]|\d+ (signs|things|reasons|ways))", text or ""):
        return "Listicle"
    return "Story"


def normalize_posts(df: pd.DataFrame) -> pd.DataFrame:
    """Guarantee the schema every downstream module expects."""
    df = df.copy()
    defaults = {"platform": "unknown", "caption": "", "hook": "Unknown", "video_length_sec": 30,
                "views": 0, "likes": 0, "comments_count": 0, "shares": 0, "saves": 0,
                "followers_gained": 0}
    for col, val in defaults.items():
        if col not in df:
            df[col] = val
    if "post_id" not in df:
        df["post_id"] = [f"P{i:04d}" for i in range(len(df))]
    if "topic" not in df:
        df["topic"] = df["caption"].map(classify_topic)
    if "caption_style" not in df:
        df["caption_style"] = df["caption"].map(infer_caption_style)
    if "retention_rate" not in df:
        df["retention_rate"] = np.nan
    df["posted_at"] = pd.to_datetime(df["posted_at"])
    for c in ["views", "likes", "comments_count", "shares", "saves", "followers_gained", "video_length_sec"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(defaults.get(c, 0))
    df["retention_rate"] = pd.to_numeric(df["retention_rate"], errors="coerce")
    med = df["retention_rate"].median() if df["retention_rate"].notna().any() else 0.5
    df["retention_rate"] = df["retention_rate"].fillna(med)
    df["views"] = df["views"].clip(lower=1)
    df["hour"] = df["posted_at"].dt.hour
    df["weekday"] = df["posted_at"].dt.day_name()
    df["time_slot"] = df["hour"].map(time_slot)
    df["format"] = df["video_length_sec"].map(format_of)
    df["week"] = df["posted_at"].dt.to_period("W").dt.start_time
    return df.sort_values("posted_at").reset_index(drop=True)
