"""Delete raw comment files older than 30 days (YouTube storage rule).

Usage:
    python -m src.collect.purge_expired            # list what would be deleted
    python -m src.collect.purge_expired --delete   # actually delete
    python -m src.collect.purge_expired --days 0 --delete
        # after refresh_dataset --apply: delete ALL raw files and labeling sheets now,
        # because dataset_v1.csv holds the refreshed text and the labels.
        # *_key.csv files (ids and labels, no comment text) are kept.

It checks data/raw/ and data/labeling/ (labeling sheets also contain comment text).
Aggregate results (kappa, counts, metrics) are not affected.
"""
import argparse
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

RETENTION_DAYS = 30
FOLDERS = [Path("data/raw"), Path("data/labeling")]
STAMP_RE = re.compile(r"(\d{8})_(\d{6})")


def file_time(path: Path) -> datetime:
    m = STAMP_RE.search(path.name)
    if m:
        return datetime.strptime("".join(m.groups()), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--delete", action="store_true")
    parser.add_argument("--days", type=int, default=RETENTION_DAYS,
                        help="delete files older than this many days (0 = all)")
    args = parser.parse_args()

    cutoff = datetime.now(timezone.utc) - timedelta(days=args.days)
    expired = [p for folder in FOLDERS if folder.exists()
               for p in folder.rglob("*") if p.is_file() and p.name != ".gitkeep"
               and not p.name.endswith("_key.csv")
               and (args.days == 0 or file_time(p) < cutoff)]
    if not expired:
        print(f"Nothing older than {args.days} days.")
        return
    for p in expired:
        print(("Deleting " if args.delete else "Expired  ") + str(p))
        if args.delete:
            p.unlink()
    if not args.delete:
        print("\nRun again with --delete to remove these files.")


if __name__ == "__main__":
    main()
