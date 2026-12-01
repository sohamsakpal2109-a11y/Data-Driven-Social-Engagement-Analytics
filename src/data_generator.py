"""Realistic synthetic dataset so the whole system runs with ZERO API keys.
Effects are deliberately embedded (topic, hook, format, posting time) so the
statistical modules have real signal to discover. Replace with real data via collector.py / CSV."""
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import config
from src.utils import SLOTS

TOPIC_BOOST = {"Social Anxiety": 1.55, "Loneliness": 1.45, "Burnout": 1.35, "Overthinking": 1.25,
               "Self-Doubt": 1.15, "Career Confusion": 1.0, "Friendship": 0.9, "Dating": 0.8}
SLOT_VIEWS = {"Morning": 0.9, "Afternoon": 0.95, "Evening": 1.2, "Night": 0.85}
SLOT_HOURS = {"Morning": [7, 8, 9, 10, 11], "Afternoon": [12, 14, 15, 16, 17],
              "Evening": [18, 19, 20, 21, 22], "Night": [23, 0, 1, 2]}

RELATABLE = ["This is literally me", "I felt this so hard", "Why does nobody talk about this?",
             "I thought I was the only one", "Saved this for the days I feel alone",
             "Needed this today, thank you", "Tag someone who does this", "Finally someone put it into words",
             "Sending this to my best friend", "This hit different at 3am", "Same here, I'm so exhausted and overwhelmed",
             "Exactly how I feel every single day", "Called out and I'm not even mad"]
NEUTRAL = ["Nice video", "Good editing", "Which app did you use for captions?", "Interesting",
           "Following for more", "First!", "lol", "What camera is this?", "Cool", "Posting time?", "Great audio"]
NEGATIVE = ["This is cringe", "Not relatable at all", "Fake", "Can't relate"]
HASHTAGS = {"Social Anxiety": "#socialanxiety #socialbattery", "Dating": "#dating #situationship",
            "Burnout": "#burnout #digitalburnout", "Loneliness": "#loneliness #alone",
            "Career Confusion": "#quarterlifecrisis #career", "Friendship": "#friendship #outgrown",
            "Self-Doubt": "#impostersyndrome #selfdoubt", "Overthinking": "#overthinking #3amthoughts"}


def generate(n_posts: int = 120, seed: int = config.SEED):
    rng = np.random.default_rng(seed)
    start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=n_posts)
    topics = list(TOPIC_BOOST)
    followers, posts, comments = 5000, [], []

    for i in range(n_posts):
        topic = str(rng.choice(topics)); boost = TOPIC_BOOST[topic]
        hook = str(rng.choice(["Visual", "Text"]))
        style = str(rng.choice(["Question", "Story", "Listicle"]))
        short = rng.random() < 0.6
        length = int(rng.integers(15, 46)) if short else int(rng.integers(60, 121))
        slot = str(rng.choice(SLOTS, p=[0.25, 0.25, 0.3, 0.2]))
        hour = int(rng.choice(SLOT_HOURS[slot]))
        day = start + timedelta(days=i, hours=hour)
        weekend = day.weekday() >= 5

        vmult = (1.35 if short else 1.0) * (1.1 if hook == "Visual" else 1.0) * SLOT_VIEWS[slot] * (1.08 if weekend else 1)
        views = int(rng.lognormal(np.log(9000), 0.45) * vmult * (0.8 + 0.2 * boost) * (1 + i / n_posts * 0.5))
        likes = int(views * rng.uniform(0.04, 0.08))
        ccount = int(views * rng.uniform(0.002, 0.006) * (1.3 if style == "Question" else 1.0) * (1 + 0.15 * (boost - 1)))
        shares = int(views * 0.006 * boost ** 1.6 * (1.1 if hook == "Text" else 1) * rng.lognormal(0, 0.25))
        saves = int(views * 0.010 * boost ** 1.4 * (1.25 if hook == "Text" else 1) * (1.2 if not short else 1)
                    * (1.15 if style == "Listicle" else 1) * rng.lognormal(0, 0.25))
        retention = float(np.clip(rng.normal(0.62 if short else 0.44, 0.07) + 0.03 * (boost - 1), 0.15, 0.95))
        gained = int(max(0, shares * 0.06 + saves * 0.035 + rng.normal(0, 8)))
        followers += gained
        pid = f"P{i:04d}"
        posts.append(dict(post_id=pid, platform="instagram", caption=f"{topic} | {style} | {HASHTAGS[topic]}",
                          topic=topic, hook=hook, caption_style=style, video_length_sec=length, posted_at=day,
                          views=views, likes=likes, comments_count=ccount, shares=shares, saves=saves,
                          retention_rate=round(retention, 3), followers_gained=gained, followers_total=followers))

        p_rel = float(np.clip(0.18 + 0.25 * (boost - 0.8) + (0.08 if hook == "Text" else 0) + rng.normal(0, 0.05), 0.05, 0.8))
        for j in range(min(ccount, 25)):
            r = rng.random()
            text = rng.choice(RELATABLE) if r < p_rel else (rng.choice(NEGATIVE) if r < p_rel + 0.06 else rng.choice(NEUTRAL))
            comments.append(dict(comment_id=f"{pid}_C{j}", post_id=pid, text=str(text),
                                 like_count=int(rng.integers(0, 60)),
                                 commented_at=day + timedelta(hours=float(rng.uniform(0.5, 72)))))
    return pd.DataFrame(posts), pd.DataFrame(comments)


# (start_level, end_level, curve_power): power>1 = accelerating
TREND_PROFILES = {"social battery": (20, 58, 1.2), "digital burnout": (15, 52, 2.0), "doomscrolling": (40, 55, 1.0),
                  "situationship": (55, 55, 1.0), "quiet quitting": (70, 35, 1.0), "imposter syndrome": (50, 52, 1.0),
                  "friendship breakup": (12, 40, 1.8), "overthinking at night": (18, 47, 1.5),
                  "loneliness epidemic": (30, 44, 1.0), "quarter life crisis": (38, 39, 1.0)}


def generate_trends(weeks: int = 26, seed: int = config.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1)
    today = pd.Timestamp.today().normalize()
    starts = [today - pd.Timedelta(weeks=weeks - k) for k in range(weeks)]
    rows = []
    for kw, (a, b, p) in TREND_PROFILES.items():
        for k, wk in enumerate(starts):
            level = a + (b - a) * (k / (weeks - 1)) ** p + rng.normal(0, 2.5)
            rows.append(dict(week_start=wk, keyword=kw, interest=float(np.clip(level, 0, 100)),
                             topic=config.TREND_KEYWORDS.get(kw, "Other"), source="simulated"))
    return pd.DataFrame(rows)
