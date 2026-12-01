"""Module 3 - Audience Sentiment Analyzer (NLP).
Tags every comment "Relatable" or "Neutral" using linguistic triggers + polarity.
Uses TextBlob if installed, otherwise a built-in lexicon, so it always runs.
CLI:  python -m src.sentiment "I thought I was the only one"
"""
import re
import sys
import pandas as pd

try:
    from textblob import TextBlob
except ImportError:
    TextBlob = None

_VADER = None
try:  # best polarity engine: NLTK VADER (downloads a tiny lexicon once; silently skipped if offline)
    import nltk
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    try:
        _VADER = SentimentIntensityAnalyzer()
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
        _VADER = SentimentIntensityAnalyzer()
except Exception:
    _VADER = None

# category -> (regex, weight). Each category counts once per comment.
TRIGGERS = {
    "identification": (r"\b(this is (literally )?me|literally me|so me|i felt this|felt this|same here|me too|i relate|"
                       r"relatable|story of my life|called out|(personally )?attacked|this hit|hits? (different|home)|"
                       r"(so|too|painfully) (true|accurate|real)|accurate it hurts|i do this|i('ve| have) been there|"
                       r"why am i like this|not me |me (at|every|when|after)|felt seen|how did you know|"
                       r"reading my mind|true for me|my therapist|same!+|i cried|made me (cry|tear up))\b", 1.0),
    "problem_awareness": (r"\b(nobody (talks|speaks)|no ?one (talks|speaks)|why (doesn'?t|does) (anyone|nobody)|"
                          r"thought i was the only|not (the only one|alone)|finally someone|put (it )?into words|"
                          r"exactly how i feel|never realized|needed this|i needed to hear)\b", 1.0),
    "need_and_save": (r"\b(saved? this|saving this|bookmark(ed)?|come back to this)\b", 0.7),
    "share_intent": (r"\b(tag (someone|a friend)|sending this|sent this|sharing this|send this to|showed (this )?to)\b", 0.7),
    "emotion_words": (r"\b(anxious|anxiety|lonely|alone|burn(ed|t)? ?out|exhausted|overthink\w*|crying|cried|tears|"
                      r"overwhelmed|scared|stressed|imposter|drained|tear up|weird)\b", 0.4),
}
NEGATION = re.compile(r"\b(not relatable|can'?t relate|don'?t relate|cringe|fake|nobody cares)\b", re.I)
POS = {"love", "great", "amazing", "beautiful", "helpful", "thank", "thanks", "good", "best", "nice", "relief", "proud", "hope", "happy", "glad"}
NEG = {"hate", "bad", "cringe", "awful", "worst", "sad", "alone", "lonely", "anxious", "tired", "exhausted", "stressed", "scared", "cry", "crying", "hurt", "fake"}
THRESHOLD = 0.6


def polarity(text: str) -> float:
    if _VADER is not None:
        return float(_VADER.polarity_scores(text)["compound"])
    if TextBlob is not None:
        return float(TextBlob(text).sentiment.polarity)
    toks = re.findall(r"[a-z']+", text.lower())
    p, n = sum(t in POS for t in toks), sum(t in NEG for t in toks)
    return (p - n) / max(p + n, 1)


def analyze(text: str) -> dict:
    text = str(text or "")
    hits, total = [], 0.0
    if not NEGATION.search(text):
        for name, (pat, w) in TRIGGERS.items():
            if re.search(pat, text, re.I):
                hits.append(name); total += w
    score = min(1.0, total / 1.2)
    return {"sentiment_polarity": round(polarity(text), 3), "relatability_score": round(score, 3),
            "trigger_hits": ",".join(hits), "label": "Relatable" if score >= THRESHOLD else "Neutral"}


def tag_comments(comments: pd.DataFrame) -> pd.DataFrame:
    if comments.empty:
        return comments.assign(sentiment_polarity=[], relatability_score=[], trigger_hits=[], label=[])
    res = pd.DataFrame([analyze(t) for t in comments["text"]], index=comments.index)
    return pd.concat([comments, res], axis=1)


def aggregate_to_posts(posts: pd.DataFrame, tagged: pd.DataFrame) -> pd.DataFrame:
    if tagged.empty:
        return posts.assign(relatable_pct=0.0, avg_polarity=0.0, comments_analyzed=0)
    g = tagged.groupby("post_id").agg(relatable_pct=("label", lambda s: (s == "Relatable").mean() * 100),
                                      avg_polarity=("sentiment_polarity", "mean"),
                                      comments_analyzed=("label", "size")).reset_index()
    out = posts.merge(g, on="post_id", how="left")
    return out.fillna({"relatable_pct": 0.0, "avg_polarity": 0.0, "comments_analyzed": 0})


def trigger_frequency(tagged: pd.DataFrame) -> pd.DataFrame:
    s = tagged["trigger_hits"].str.split(",").explode()
    s = s[s.notna() & (s != "")]
    return s.value_counts().rename_axis("trigger").reset_index(name="count")


if __name__ == "__main__":
    for t in sys.argv[1:] or ["I thought I was the only one", "Nice video"]:
        print(t, "->", analyze(t))
