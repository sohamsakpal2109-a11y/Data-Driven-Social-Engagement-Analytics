"""Module 1 - Content Performance Tracker (Data Extraction Engine).

Sources (all free):
  * Instagram Graph API  - your own Business/Creator account (shares, saves, reach, comments)
  * YouTube Data API v3  - free quota 10,000 units/day (public views/likes/comments only)
  * CSV import           - export from Instagram Insights / YouTube Studio, fill the template
  * Demo                 - synthetic data (src/data_generator.py), no keys needed

Note: official APIs are used instead of scraping Instagram (scraping violates its Terms of Service
and breaks often). Selenium/BeautifulSoup are only worth using on pages that permit scraping.
"""
import os
import pandas as pd
import requests
from src.utils import normalize_posts

GRAPH = "https://graph.facebook.com/v19.0"
YT = "https://www.googleapis.com/youtube/v3"


def fetch_instagram(limit: int = 50):
    token, uid = os.getenv("IG_ACCESS_TOKEN"), os.getenv("IG_USER_ID")
    if not (token and uid):
        raise RuntimeError("Set IG_ACCESS_TOKEN and IG_USER_ID in .env (see README, 'Real data' section).")
    r = requests.get(f"{GRAPH}/{uid}/media", timeout=30, params={
        "fields": "id,caption,media_type,timestamp,like_count,comments_count", "limit": limit, "access_token": token})
    r.raise_for_status()
    posts, comments = [], []
    for m in r.json().get("data", []):
        ins = {}
        for metrics in ("reach,saved,shares,views", "reach,saved,shares"):  # fall back if 'views' unsupported
            ir = requests.get(f"{GRAPH}/{m['id']}/insights", timeout=30,
                              params={"metric": metrics, "access_token": token})
            if ir.ok:
                ins = {d["name"]: d["values"][0]["value"] for d in ir.json().get("data", [])}
                break
        posts.append(dict(post_id=m["id"], platform="instagram", caption=m.get("caption", ""),
                          posted_at=m["timestamp"], views=ins.get("views", ins.get("reach", 0)),
                          likes=m.get("like_count", 0), comments_count=m.get("comments_count", 0),
                          shares=ins.get("shares", 0), saves=ins.get("saved", 0)))
        cr = requests.get(f"{GRAPH}/{m['id']}/comments", timeout=30, params={
            "fields": "id,text,timestamp,like_count", "limit": 100, "access_token": token})
        for c in cr.json().get("data", []) if cr.ok else []:
            comments.append(dict(comment_id=c["id"], post_id=m["id"], text=c.get("text", ""),
                                 like_count=c.get("like_count", 0), commented_at=c.get("timestamp")))
    return normalize_posts(pd.DataFrame(posts)), pd.DataFrame(comments)


def fetch_youtube(max_videos: int = 50):
    key, channel = os.getenv("YOUTUBE_API_KEY"), os.getenv("YOUTUBE_CHANNEL_ID")
    if not (key and channel):
        raise RuntimeError("Set YOUTUBE_API_KEY and YOUTUBE_CHANNEL_ID in .env")
    ch = requests.get(f"{YT}/channels", params={"part": "contentDetails", "id": channel, "key": key}, timeout=30).json()
    uploads = ch["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]
    items = requests.get(f"{YT}/playlistItems", timeout=30, params={
        "part": "contentDetails", "playlistId": uploads, "maxResults": min(max_videos, 50), "key": key}).json()["items"]
    ids = ",".join(i["contentDetails"]["videoId"] for i in items)
    vids = requests.get(f"{YT}/videos", timeout=30, params={
        "part": "snippet,statistics,contentDetails", "id": ids, "key": key}).json()["items"]
    posts, comments = [], []
    for v in vids:
        s, st = v["snippet"], v["statistics"]
        posts.append(dict(post_id=v["id"], platform="youtube", caption=s["title"] + " " + s.get("description", "")[:300],
                          posted_at=s["publishedAt"], views=int(st.get("viewCount", 0)),
                          likes=int(st.get("likeCount", 0)), comments_count=int(st.get("commentCount", 0)),
                          video_length_sec=_iso_seconds(v["contentDetails"]["duration"])))
        cr = requests.get(f"{YT}/commentThreads", timeout=30, params={
            "part": "snippet", "videoId": v["id"], "maxResults": 100, "key": key})
        for c in cr.json().get("items", []) if cr.ok else []:
            sn = c["snippet"]["topLevelComment"]["snippet"]
            comments.append(dict(comment_id=c["id"], post_id=v["id"], text=sn["textDisplay"],
                                 like_count=sn.get("likeCount", 0), commented_at=sn["publishedAt"]))
    print("NOTE: YouTube's public API has no shares/saves/retention. Add them from YouTube Studio via CSV for full accuracy.")
    return normalize_posts(pd.DataFrame(posts)), pd.DataFrame(comments)


def _iso_seconds(d: str) -> int:
    import re
    m = re.match(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", d)
    h, mi, s = (int(x) if x else 0 for x in m.groups())
    return h * 3600 + mi * 60 + s


def load_csv(posts_path: str, comments_path=None):
    posts = normalize_posts(pd.read_csv(posts_path))
    comments = pd.read_csv(comments_path) if comments_path else pd.DataFrame(
        columns=["comment_id", "post_id", "text", "like_count", "commented_at"])
    return posts, comments
