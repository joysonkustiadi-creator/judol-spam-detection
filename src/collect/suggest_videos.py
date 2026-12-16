"""Suggest candidate videos for configs/videos.yaml.

Mode 1, trending charts (today's most popular videos in Indonesia):
    python -m src.collect.suggest_videos                      # default categories, top 10 each
    python -m src.collect.suggest_videos --categories 20 25   # only Gaming and News
    Cost: 1 quota unit per category.

Mode 2, search a past period (trending charts cannot look back in time):
    python -m src.collect.suggest_videos --search --categories 20 \
        --published-after 2025-05-01 --published-before 2025-06-01
    python -m src.collect.suggest_videos --search --query "mobile legends" ...
    Results are Indonesian-region, Indonesian-language videos sorted by view count.
    Cost: about 101 units per category or query (search.list = 100, videos.list = 1).

Output:
- A table per category: rank, video ID, comment count, channel, title.
- A ready-to-paste YAML block for configs/videos.yaml. The note records the
  chart, category and date, so the selection is documented for the report.
- data/raw/suggested_videos_<timestamp>.csv (git-ignored, contains titles).

Trending charts do not cover regional creators or government channels:
add 3-4 of those to configs/videos.yaml by hand.
"""
import argparse
import csv
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

API_URL = "https://www.googleapis.com/youtube/v3/videos"
SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"

# YouTube category ID -> (display name, channel_type used in videos.yaml)
CATEGORIES = {
    "20": ("Gaming", "gaming"),
    "25": ("News & Politics", "news"),
    "24": ("Entertainment", "entertainment"),
    "23": ("Comedy", "entertainment"),
    "22": ("People & Blogs", "people_blogs"),
    "10": ("Music", "music"),
}
DEFAULT_CATEGORIES = ["20", "25", "24", "22", "23"]


def fetch_chart(category_id: str, api_key: str, region: str, n: int):
    """Return (videos, error). Each video is a dict."""
    params = {
        "part": "snippet,statistics",
        "chart": "mostPopular",
        "regionCode": region,
        "videoCategoryId": category_id,
        "maxResults": min(n, 50),
        "key": api_key,
    }
    resp = requests.get(API_URL, params=params, timeout=30)
    if resp.status_code != 200:
        return [], _reason(resp)
    videos = _parse_videos(resp.json().get("items", []))
    return videos, None


def _parse_videos(items):
    videos = []
    for rank, item in enumerate(items, start=1):
        stats = item.get("statistics", {})
        snip = item.get("snippet", {})
        videos.append({
            "rank": rank,
            "video_id": item["id"],
            "comments": int(stats["commentCount"]) if "commentCount" in stats else None,
            "views": int(stats.get("viewCount", 0)),
            "channel": snip.get("channelTitle", ""),
            "title": snip.get("title", ""),
            "published": snip.get("publishedAt", "")[:10],
        })
    return videos


def search_period(category_id, query, api_key, region, after, before, n):
    """search.list (100 units) then videos.list for comment counts (1 unit).
    Returns (videos, units, error)."""
    params = {
        "part": "snippet", "type": "video", "order": "viewCount",
        "regionCode": region, "relevanceLanguage": "id",
        "publishedAfter": f"{after}T00:00:00Z", "publishedBefore": f"{before}T00:00:00Z",
        "maxResults": min(n, 50), "key": api_key,
    }
    if category_id:
        params["videoCategoryId"] = category_id
    if query:
        params["q"] = query
    resp = requests.get(SEARCH_URL, params=params, timeout=30)
    if resp.status_code != 200:
        return [], 100, _reason(resp)
    ids = [it["id"]["videoId"] for it in resp.json().get("items", []) if "videoId" in it.get("id", {})]
    if not ids:
        return [], 100, None
    resp = requests.get(API_URL, params={"part": "snippet,statistics", "id": ",".join(ids),
                                         "key": api_key}, timeout=30)
    if resp.status_code != 200:
        return [], 101, _reason(resp)
    by_id = {it["id"]: it for it in resp.json().get("items", [])}
    ordered = [by_id[i] for i in ids if i in by_id]   # keep search (view-count) order
    return _parse_videos(ordered), 101, None


def _reason(resp):
    try:
        return resp.json()["error"]["errors"][0]["reason"]
    except Exception:
        return f"http_{resp.status_code}"


def short(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--categories", nargs="*", default=DEFAULT_CATEGORIES,
                        help="YouTube category IDs: " + ", ".join(
                            f"{k}={v[0]}" for k, v in CATEGORIES.items()))
    parser.add_argument("--per-category", type=int, default=10)
    parser.add_argument("--min-comments", type=int, default=200,
                        help="hide videos with fewer comments (default 200)")
    parser.add_argument("--region", default="ID")
    parser.add_argument("--search", action="store_true",
                        help="search a past period instead of today's trending charts")
    parser.add_argument("--query", nargs="*", default=[],
                        help="search terms (each term is one search); used with --search")
    parser.add_argument("--published-after", default="2025-05-01", help="YYYY-MM-DD")
    parser.add_argument("--published-before", default="2025-06-01", help="YYYY-MM-DD")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("YOUTUBE_API_KEY")
    if not api_key or api_key.startswith("AIza...") or api_key == "AIza":
        sys.exit("Set a real YOUTUBE_API_KEY in .env first.")

    now = datetime.now(timezone.utc)
    today = now.date().isoformat()
    rows, yaml_lines, units = [], [], 0
    seen = set()  # a video can trend in two categories; list it once

    if args.search:
        jobs = ([("q", q) for q in args.query] if args.query
                else [("cat", c) for c in args.categories])
    else:
        jobs = [("chart", c) for c in args.categories]

    for kind, value in jobs:
        if kind == "q":
            name, ctype = f'search "{value}"', "gaming" if "20" in args.categories else "other"
            cat_for_search = args.categories[0] if len(args.categories) == 1 else None
            videos, u, error = search_period(cat_for_search, value, api_key, args.region,
                                             args.published_after, args.published_before,
                                             args.per_category)
        elif kind == "cat":
            name, ctype = CATEGORIES.get(value, (f"category {value}", "other"))
            videos, u, error = search_period(value, None, api_key, args.region,
                                             args.published_after, args.published_before,
                                             args.per_category)
            name = f"{name}, published {args.published_after} to {args.published_before}"
        else:
            name, ctype = CATEGORIES.get(value, (f"category {value}", "other"))
            videos, error = fetch_chart(value, api_key, args.region, args.per_category)
            u = 1
        units += u
        print(f"\n=== {name} ===")
        if error:
            print(f"  not available: {error}")
            if error in ("quotaExceeded", "dailyLimitExceeded"):
                break
            continue
        dupes = [v for v in videos if v["video_id"] in seen]
        shown = [v for v in videos if v["video_id"] not in seen
                 and v["comments"] is not None and v["comments"] >= args.min_comments]
        hidden = len(videos) - len(shown) - len(dupes)
        seen.update(v["video_id"] for v in videos)
        if not shown:
            print("  no videos with enough comments")
        else:
            print(f"  {'#':>2}  {'video_id':<12} {'published':<10} {'comments':>8}  {'channel':<20} title")
        source = (f"search {args.region} {args.published_after}..{args.published_before}"
                  if args.search else f"trending {args.region} {today}")
        for v in shown:
            print(f"  {v['rank']:>2}  {v['video_id']:<12} {v.get('published', ''):<10} "
                  f"{v['comments']:>8}  {short(v['channel'], 20):<20} {short(v['title'], 55)}")
            rows.append({"source": source, "category": name, "channel_type": ctype,
                         "retrieved_on": today, **v})
            label = value if kind == "q" else CATEGORIES.get(value, (value,))[0]
            yaml_lines += [
                f"  - video_id: {v['video_id']}",
                f"    channel_type: {ctype}",
                f'    note: "{source}, {label} #{v["rank"]}, published {v.get("published", "")}"',
            ]
        if hidden:
            print(f"  ({hidden} hidden: comments disabled or fewer than {args.min_comments})")
        if dupes:
            print(f"  ({len(dupes)} already listed above)")

    if rows:
        out = Path("data/raw") / f"suggested_videos_{now:%Y%m%d_%H%M%S}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved {len(rows)} suggestions to {out} (git-ignored).")

        print("\n--- Paste the entries you choose under 'videos:' in configs/videos.yaml ---")
        print("\n".join(yaml_lines))
    print(f"\nQuota used: about {units} units.")
    if not args.search:
        print("Remember to add 3-4 regional and government videos by hand.")


if __name__ == "__main__":
    main()
