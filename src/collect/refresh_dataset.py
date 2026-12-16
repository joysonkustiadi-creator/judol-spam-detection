"""Refresh our own YouTube comments inside the labeled dataset (YouTube API data may be stored
for at most 30 days; refreshing re-downloads it, so the 30 days start again).

Usage:
    python -m src.collect.refresh_dataset            # dry run: shows what would change
    python -m src.collect.refresh_dataset --apply    # rewrite dataset_v1.csv + split files

What it does:
- Re-downloads every own comment by ID with comments.list (1 quota unit per 50 IDs,
  so ~40 units for 2,000 comments).
- Comments that were deleted / hidden since collection are REMOVED from the dataset and
  from every split file (we may not keep them).
- Comments whose text changed get the new (anonymized) text. Their label is kept but the
  row is listed in logs/refresh_log.csv so you can re-check it.
- Santika rows are untouched (CC BY 4.0 dataset, not covered by the API rule).
- Writes logs/refresh_log.csv (ids + status only, no comment text).

Run it before every 30-day deadline (first: by 15 Dec 2026, then by 12 Jan 2027), then run
`python -m src.collect.purge_expired --delete` to delete the old raw files and labeling
sheets, which are no longer needed once dataset_v1.csv exists.
"""
import argparse
import csv
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from src.collect.anonymize import anonymize_text

URL = "https://www.googleapis.com/youtube/v3/comments"
DATASET = Path("data/processed/dataset_v1.csv")
SPLIT_DIR = Path("data/processed/splits")
LOG = Path("logs/refresh_log.csv")


def fetch(ids, api_key):
    """Return {comment_id: anonymized text} for the IDs that still exist."""
    found = {}
    for i in range(0, len(ids), 50):
        chunk = ids[i:i + 50]
        # comments.list with `id` rejects pagination parameters (maxResults/pageToken)
        params = {"part": "snippet", "id": ",".join(chunk), "textFormat": "plainText",
                  "key": api_key}
        for attempt in range(3):
            r = requests.get(URL, params=params, timeout=30)
            if r.status_code == 200:
                break
            time.sleep(2 * (attempt + 1))
        else:
            sys.exit(f"API error {r.status_code}: {r.text[:300]}")
        for item in r.json().get("items", []):
            s = item["snippet"]
            found[item["id"]] = anonymize_text(s.get("textDisplay") or s.get("textOriginal") or "")
        print(f"  {min(i + 50, len(ids))}/{len(ids)} checked", end="\r")
    print()
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    load_dotenv()
    key = os.getenv("YOUTUBE_API_KEY")
    if not key:
        sys.exit("YOUTUBE_API_KEY missing in .env")

    df = pd.read_csv(DATASET, dtype=str, keep_default_na=False)
    own = df[df.source == "own"]
    found = fetch(own.comment_id.tolist(), key)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    status = {}
    for uid, cid, text in zip(own.uid, own.comment_id, own.text):
        if cid not in found:
            status[uid] = "removed"
        elif found[cid].strip() != text.strip():
            status[uid] = "text_changed"
        else:
            status[uid] = "unchanged"
    counts = pd.Series(status).value_counts().to_dict()
    print(f"own comments: {len(own)} | " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    removed = {u for u, s in status.items() if s == "removed"}
    removed_spam = int(own[own.uid.isin(removed)].label.eq("spam").sum())
    print(f"removed rows that were spam: {removed_spam} (spam is often deleted by YouTube/creators)")

    if not args.apply:
        print("Dry run. Add --apply to rewrite the dataset and split files.")
        return

    new_text = {u: found[c] for u, c in zip(own.uid, own.comment_id) if c in found}

    def update(frame):
        frame = frame[~frame.uid.isin(removed)].copy()
        mask = frame.uid.isin(new_text.keys())
        frame.loc[mask, "text"] = frame.loc[mask, "uid"].map(new_text)
        return frame

    update(df).to_csv(DATASET, index=False)
    for f in sorted(SPLIT_DIR.glob("*.csv")):
        before = pd.read_csv(f, dtype=str, keep_default_na=False)
        after = update(before)
        after.to_csv(f, index=False)
        print(f"{f.name}: {len(before)} -> {len(after)} rows")

    LOG.parent.mkdir(exist_ok=True)
    new_file = not LOG.exists()
    with LOG.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(["refreshed_at", "uid", "comment_id", "label", "status"])
        for uid, cid, lab in zip(own.uid, own.comment_id, own.label):
            w.writerow([now, uid, cid, lab, status[uid]])
    print(f"Done. Log: {LOG}. Re-run the models (python -m src.models.run_all) so the reported "
          f"numbers match the refreshed data.")


if __name__ == "__main__":
    main()
