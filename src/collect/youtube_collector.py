"""Collect public comments from a list of YouTube videos.

Usage:
    python -m src.collect.youtube_collector --config configs/videos.yaml

What it does:
- Calls commentThreads.list (1 quota unit per call, up to 100 threads per call).
- Drops author names and channel IDs. Keeps only a salted hash of the author
  channel ID so we can group comments by account (to prevent leakage) without
  storing who the account is.
- Replaces @mentions and channel URLs (see anonymize.py).
- Writes data/raw/comments_<timestamp>.csv  (git-ignored, delete within 30 days)
- Appends one row per video to logs/collection_log.csv (quota used, expiry date).
"""
import argparse
import csv
import hashlib
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
import yaml
from dotenv import load_dotenv

from src.collect.anonymize import anonymize_text

API_URL = "https://www.googleapis.com/youtube/v3/commentThreads"
REPLIES_URL = "https://www.googleapis.com/youtube/v3/comments"
MAX_REPLIES_PER_THREAD = 200
RETENTION_DAYS = 30
RAW_DIR = Path("data/raw")
LOG_PATH = Path("logs/collection_log.csv")

FIELDS = [
    "comment_id", "parent_id", "is_reply", "video_id", "channel_id", "channel_type",
    "author_hash", "published_at", "like_count", "text", "retrieved_at",
]


class QuotaExceeded(Exception):
    pass


def hash_author(channel_id: str, salt: str) -> str:
    if not channel_id:
        return ""
    return hashlib.sha256((salt + channel_id).encode("utf-8")).hexdigest()[:16]


def comment_row(snippet: dict, comment_id: str, parent_id: str, video_id: str,
                channel_type: str, salt: str, retrieved_at: str, channel_id: str = "") -> dict:
    author_id = (snippet.get("authorChannelId") or {}).get("value", "")
    raw_text = snippet.get("textDisplay") or snippet.get("textOriginal") or ""
    return {
        "comment_id": comment_id,
        "parent_id": parent_id,
        "is_reply": bool(parent_id),
        "video_id": video_id,
        "channel_id": channel_id,       # the video's channel (public), used for grouped splits
        "channel_type": channel_type,
        "author_hash": hash_author(author_id, salt),
        "published_at": snippet.get("publishedAt", ""),
        "like_count": snippet.get("likeCount", 0),
        "text": anonymize_text(raw_text),
        "retrieved_at": retrieved_at,
    }


def fetch_all_replies(parent_id: str, api_key: str):
    """All replies to one thread via comments.list (1 unit per 100 replies).
    Returns (snippets_with_ids, units, error_reason_or_None)."""
    out, units, page_token = [], 0, None
    while len(out) < MAX_REPLIES_PER_THREAD:
        params = {"part": "snippet", "parentId": parent_id, "maxResults": 100,
                  "textFormat": "plainText", "key": api_key}
        if page_token:
            params["pageToken"] = page_token
        resp = requests.get(REPLIES_URL, params=params, timeout=30)
        units += 1
        if resp.status_code != 200:
            return out, units, _error_reason(resp)
        data = resp.json()
        out += [(c["id"], c["snippet"]) for c in data.get("items", [])]
        page_token = data.get("nextPageToken")
        if not page_token:
            break
        time.sleep(0.1)
    return out, units, None


def fetch_video(video_id: str, channel_type: str, api_key: str, salt: str,
                max_threads: int, order: str, include_replies,
                retrieved_at: str):
    """Return (rows, quota_units_used, status).

    include_replies: "none", "first5" (replies embedded in each thread, free) or
    "all" (extra comments.list calls for threads with more than 5 replies).
    True/False from older configs mean "first5"/"none".
    """
    if include_replies is True:
        include_replies = "first5"
    elif include_replies is False:
        include_replies = "none"
    rows, units, threads, page_token = [], 0, 0, None
    part = "snippet" if include_replies == "none" else "snippet,replies"
    while threads < max_threads:
        params = {
            "part": part,
            "videoId": video_id,
            "maxResults": min(100, max_threads - threads),
            "order": order,
            "textFormat": "plainText",
            "key": api_key,
        }
        if page_token:
            params["pageToken"] = page_token
        resp = requests.get(API_URL, params=params, timeout=30)
        units += 1  # every request costs at least 1 unit, even failed ones
        if resp.status_code != 200:
            reason = _error_reason(resp)
            if reason in ("quotaExceeded", "dailyLimitExceeded"):
                raise QuotaExceeded(reason)
            return rows, units, f"error:{reason}"
        data = resp.json()
        for item in data.get("items", []):
            top = item["snippet"]["topLevelComment"]
            channel_id = item["snippet"].get("channelId", "")
            rows.append(comment_row(top["snippet"], top["id"], "", video_id,
                                    channel_type, salt, retrieved_at, channel_id))
            embedded = (item.get("replies") or {}).get("comments", [])
            total_replies = int(item["snippet"].get("totalReplyCount", 0))
            if include_replies == "all" and total_replies > len(embedded):
                replies, u, err = fetch_all_replies(top["id"], api_key)
                units += u
                if err in ("quotaExceeded", "dailyLimitExceeded"):
                    raise QuotaExceeded(err)
            elif include_replies == "none":
                replies = []
            else:
                replies = [(r["id"], r["snippet"]) for r in embedded]
            for rid, rsnip in replies:
                rows.append(comment_row(rsnip, rid, top["id"], video_id,
                                        channel_type, salt, retrieved_at, channel_id))
            threads += 1
        page_token = data.get("nextPageToken")
        if not page_token:
            break
        time.sleep(0.2)
    return rows, units, "ok"


def _error_reason(resp) -> str:
    try:
        return resp.json()["error"]["errors"][0]["reason"]
    except Exception:
        return f"http_{resp.status_code}"


def append_log(entries):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_file = not LOG_PATH.exists()
    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(entries[0].keys()))
        if new_file:
            writer.writeheader()
        writer.writerows(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/videos.yaml")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("YOUTUBE_API_KEY")
    salt = os.getenv("AUTHOR_HASH_SALT")
    if not api_key:
        sys.exit("YOUTUBE_API_KEY missing. Copy .env.example to .env and fill it in.")
    if not salt:
        sys.exit("AUTHOR_HASH_SALT missing in .env (any long random string, same for both teammates).")

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    opts = cfg.get("collection", {})
    videos = [v for v in cfg["videos"]
              if not str(v["video_id"]).startswith(("REPLACE_ME", "PASTE_ID"))]
    if not videos:
        sys.exit("No real video IDs in the config yet.")

    now = datetime.now(timezone.utc)
    retrieved_at = now.isoformat(timespec="seconds")
    expires_on = (now + timedelta(days=RETENTION_DAYS)).date().isoformat()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / f"comments_{now:%Y%m%d_%H%M%S}.csv"

    all_rows, log_entries, total_units = [], [], 0
    for v in videos:
        status = "ok"
        try:
            rows, units, status = fetch_video(
                v["video_id"], v["channel_type"], api_key, salt,
                int(opts.get("max_comments_per_video", 500)),
                opts.get("order", "time"),
                opts.get("include_replies", "first5"),
                retrieved_at,
            )
        except QuotaExceeded as e:
            rows, units, status = [], 1, f"stopped:{e}"
        all_rows.extend(rows)
        total_units += units
        log_entries.append({
            "run_at": retrieved_at, "video_id": v["video_id"],
            "channel_type": v["channel_type"], "n_comments": len(rows),
            "quota_units": units, "status": status, "output_file": out_path.name,
            "delete_by": expires_on,
        })
        print(f"{v['video_id']:<15} {v['channel_type']:<13} {len(rows):>5} comments  "
              f"{units:>3} units  {status}")
        if status.startswith("stopped"):
            print("Daily quota reached. Stopping; rerun after the quota resets.")
            break

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)
    append_log(log_entries)

    print(f"\nSaved {len(all_rows)} comments to {out_path}")
    print(f"Quota used this run: about {total_units} units (daily default: 10,000)")
    print(f"Delete or refresh this file by {expires_on} (YouTube 30-day storage rule).")


if __name__ == "__main__":
    main()
