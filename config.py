"""Central configuration for the Data-Driven Social Engagement Initiative."""
import os
from pathlib import Path

try:  # optional: loads .env if python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"
for _d in (DATA_DIR, REPORT_DIR):
    _d.mkdir(exist_ok=True)

# Free default = SQLite file (zero setup). For PostgreSQL/MySQL set DB_URL in .env, e.g.
# postgresql+psycopg2://user:pass@host:5432/dbname   (Supabase / Neon free tiers work)
DB_URL = os.getenv("DB_URL", f"sqlite:///{(DATA_DIR / 'engagement.db').as_posix()}")

SEED = 42
ALPHA = 0.05  # significance level for A/B tests

# Viral Coefficient weights: high-value actions >> passive actions
WEIGHTS = {"shares": 5.0, "saves": 4.0, "comments": 2.0, "likes": 0.5}

# Keyword -> topic mapping used to label real posts from captions/hashtags
TOPIC_KEYWORDS = {
    "Social Anxiety": ["social anxiety", "anxious", "awkward", "social battery", "small talk", "overwhelmed"],
    "Dating": ["dating", "situationship", "ghosted", "crush", "texting", "red flag", "relationship"],
    "Burnout": ["burnout", "burned out", "exhausted", "overworked", "drained", "quiet quitting"],
    "Loneliness": ["lonely", "loneliness", "alone", "isolated", "no friends"],
    "Career Confusion": ["career", "quarter life", "job", "lost in life", "purpose"],
    "Friendship": ["friend", "friendship", "outgrown", "drifted"],
    "Self-Doubt": ["self doubt", "imposter", "not good enough", "comparison", "insecure"],
    "Overthinking": ["overthink", "overthinking", "spiral", "3am thoughts", "rumination"],
}

# External trend keywords -> topic they feed
TREND_KEYWORDS = {
    "social battery": "Social Anxiety",
    "situationship": "Dating",
    "digital burnout": "Burnout",
    "quiet quitting": "Burnout",
    "loneliness epidemic": "Loneliness",
    "quarter life crisis": "Career Confusion",
    "friendship breakup": "Friendship",
    "imposter syndrome": "Self-Doubt",
    "overthinking at night": "Overthinking",
    "doomscrolling": "Overthinking",
}
