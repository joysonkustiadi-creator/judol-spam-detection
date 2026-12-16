"""Build the MAIN labeling sheets (plan a: everything human-labeled).

Usage:
    python -m src.labeling.make_main_sheets --santika "D:/path/Dataset_Youtube_Online_Gambling_Promotions.xlsx"

What goes into the batch (all numbers are adjustable):
  Own scraped data (data/raw/comments_*.csv), excluding every comment already in the pilot:
    candidate  : all spam candidates, max 3 copies of the same text   (--max-candidates 600)
    random     : uniform sample of all comments                         (--n-random 500)
    hard_neg   : comments with words shared with spam but no strong signal (--n-hard 200)
    full_video : EVERY comment of the listed spam-dense videos           (--full-videos ...)
  Santika et al. 2025 dataset (CC BY 4.0), duplicate Comment Ids and texts removed:
    santika_recheck   : rows THEY labeled, relabeled blind by you (their label is in the key only)
    santika_unlabeled : rows they did not label; about 2/3 heuristic candidates, 1/3 random

Each annotator gets half of the items plus a shared OVERLAP set (--overlap 0.10) that both
label, so agreement can be checked again. Order is shuffled separately in each sheet.

Outputs (git-ignored, in data/labeling/):
    main_<stamp>_annotator_A.xlsx, main_<stamp>_annotator_B.xlsx
    main_<stamp>_key.csv   hidden key: source, pool, video, template, Santika label, signals
"""
import argparse
from pathlib import Path

import pandas as pd

from src.collect.anonymize import anonymize_text
from src.labeling.heuristics import is_hard_negative_candidate, score_frame, template_id
from src.labeling.make_sheets import MAX_PER_TEMPLATE, OUT_DIR, RAW_DIR, load_raw, write_sheet

DEFAULT_FULL_VIDEOS = ["NjD96D388FQ", "Nc23XBFFU68", "UQ91PgK0uxA"]


def own_items(paths, pilot_ids, args):
    df = load_raw(paths)
    df = df[~df["comment_id"].isin(pilot_ids)]
    df = score_frame(df)
    rng = args.seed

    full = df[df["video_id"].isin(args.full_videos)].assign(pool="full_video")
    rest = df.drop(full.index)

    cand = (rest[rest["cand_score"] >= 2.0]
            .sample(frac=1, random_state=rng)
            .sort_values("cand_score", ascending=False, kind="stable")
            .groupby("template_id").head(MAX_PER_TEMPLATE)
            .head(args.max_candidates).assign(pool="candidate"))
    rest = rest.drop(cand.index)

    rnd = rest.sample(n=min(args.n_random, len(rest)), random_state=rng).assign(pool="random")
    rest = rest.drop(rnd.index)

    sig_cols = [c for c in rest.columns if c.startswith("sig_")]
    hard_mask = [is_hard_negative_candidate(t, s)
                 for t, s in zip(rest["text"], rest[sig_cols].to_dict("records"))]
    hard = (rest[hard_mask].sample(frac=1, random_state=rng)
            .groupby("template_id").head(MAX_PER_TEMPLATE)
            .head(args.n_hard).assign(pool="hard_neg"))

    items = pd.concat([full, cand, rnd, hard])
    items["source"] = "own"
    items["santika_class"] = ""
    return items


def santika_items(path, args, own_templates):
    raw = pd.read_excel(path)
    raw = raw.rename(columns={"Comment": "text", "Comment Id": "comment_id", "Class": "santika_class"})
    raw["text"] = raw["text"].astype(str).apply(anonymize_text)
    raw = raw.drop_duplicates("comment_id")
    raw["santika_class"] = raw["santika_class"].fillna("")
    df = score_frame(raw)
    # one row per distinct text, and none that copies a text from our own batch
    df = df.drop_duplicates("template_id")
    df = df[~df["template_id"].isin(own_templates)]
    rng = args.seed

    labeled = df[df["santika_class"] != ""]
    recheck = labeled.sample(n=min(args.santika_recheck, len(labeled)),
                             random_state=rng).assign(pool="santika_recheck")

    unl = df[df["santika_class"] == ""]
    n_cand = round(args.santika_unlabeled * 2 / 3)
    cand = unl[unl["cand_score"] >= 2.0]
    cand = cand.sample(n=min(n_cand, len(cand)), random_state=rng)
    others = unl.drop(cand.index)
    others = others.sample(n=min(args.santika_unlabeled - len(cand), len(others)), random_state=rng)
    new = pd.concat([cand, others]).assign(pool="santika_unlabeled")

    items = pd.concat([recheck, new])
    items["source"] = "santika"
    for col in ("video_id", "channel_type", "is_reply", "author_hash"):
        items[col] = ""
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--santika", required=True, help="path to Santika's .xlsx file")
    parser.add_argument("--pilot-key", default=None,
                        help="pilot key CSV (default: newest data/labeling/pilot_*_key.csv)")
    parser.add_argument("--full-videos", nargs="*", default=DEFAULT_FULL_VIDEOS)
    parser.add_argument("--max-candidates", type=int, default=600)
    parser.add_argument("--n-random", type=int, default=500)
    parser.add_argument("--n-hard", type=int, default=200)
    parser.add_argument("--santika-recheck", type=int, default=200)
    parser.add_argument("--santika-unlabeled", type=int, default=600)
    parser.add_argument("--overlap", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    paths = sorted(RAW_DIR.glob("comments_*.csv"))
    if not paths:
        raise SystemExit("No raw files in data/raw/.")
    pilot_key = Path(args.pilot_key) if args.pilot_key else max(OUT_DIR.glob("pilot_*_key.csv"))
    pilot_ids = set(pd.read_csv(pilot_key, dtype=str)["comment_id"])
    stamp = min(p.stem.replace("comments_", "") for p in paths)

    own = own_items(paths, pilot_ids, args)
    sant = santika_items(args.santika, args, set(own["template_id"]))
    items = pd.concat([own, sant], ignore_index=True)
    items = items.sample(frac=1, random_state=args.seed).reset_index(drop=True)
    items.insert(0, "item_id", [f"M{i:05d}" for i in range(1, len(items) + 1)])

    # overlap labeled by both; the rest split in half
    overlap = items.sample(frac=args.overlap, random_state=args.seed + 1)
    rest = items.drop(overlap.index)
    half = len(rest) // 2
    a_only, b_only = rest.iloc[:half], rest.iloc[half:]
    items["assigned_to"] = "B"
    items.loc[a_only.index, "assigned_to"] = "A"
    items.loc[overlap.index, "assigned_to"] = "both"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prefix = OUT_DIR / f"main_{stamp}"
    write_sheet(pd.concat([a_only, overlap]), f"{prefix}_annotator_A.xlsx", seed=args.seed + 2)
    write_sheet(pd.concat([b_only, overlap]), f"{prefix}_annotator_B.xlsx", seed=args.seed + 3)
    key_cols = ["item_id", "assigned_to", "source", "pool", "comment_id", "video_id",
                "channel_type", "is_reply", "template_id", "dup_count", "author_hash",
                "santika_class", "cand_score", "likely_type", "brand_tokens"]
    items[key_cols].to_csv(f"{prefix}_key.csv", index=False)

    print(f"Own comments loaded: excluding {len(pilot_ids)} pilot comments")
    print("\nItems by source and pool:")
    print(items.groupby(["source", "pool"]).size().to_string())
    print(f"\nTotal items: {len(items)} | overlap (both label): {len(overlap)}")
    print(f"Annotator A: {len(a_only) + len(overlap)} items | "
          f"Annotator B: {len(b_only) + len(overlap)} items")
    print(f"\nWrote {prefix}_annotator_A.xlsx, _annotator_B.xlsx and _key.csv")
    print("Do NOT open the key file until both sheets are finished.")


if __name__ == "__main__":
    main()
