"""Diagnose why few spam candidates were found. Prints aggregate counts only.

Usage:
    python -m src.labeling.diagnose                 # counts only (safe to share)
    python -m src.labeling.diagnose --show 20       # ALSO prints the 20 highest-scoring
                                                    # comments locally. Do not paste
                                                    # those texts into chats or the repo.
"""
import argparse
from pathlib import Path

import pandas as pd

from src.labeling.heuristics import AMBIGUOUS_RE, normalize, score_frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", nargs="*")
    parser.add_argument("--show", type=int, default=0)
    args = parser.parse_args()

    paths = [Path(p) for p in args.raw] if args.raw else sorted(Path("data/raw").glob("comments_*.csv"))
    df = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in paths])
    df = df[df["text"].str.strip() != ""].drop_duplicates("comment_id").reset_index(drop=True)

    df = score_frame(df)
    df["score"] = df["cand_score"]
    df["is_reply"] = df["is_reply"].astype(str).str.lower() == "true"
    df["ambiguous_word"] = df["text"].apply(lambda t: bool(AMBIGUOUS_RE.search(normalize(t))))
    df["non_ascii_letters"] = df["text"].apply(
        lambda t: any(ord(c) > 127 and c.isalpha() for c in t))

    n = len(df)
    def pct(x): return f"{x} ({x / n:.1%})"

    print(f"Comments: {n} from {df['video_id'].nunique()} videos")
    print(f"Replies: {pct(df['is_reply'].sum())}")
    print("\nSignal counts (a comment can have several):")
    print(f"  gambling term        {pct((df['sig_terms'] > 0).sum())}")
    print(f"  2+ gambling terms    {pct((df['sig_terms'] >= 2).sum())}")
    print(f"  invitation phrase    {pct((df['sig_invite'] > 0).sum())}")
    print(f"  site-name pattern    {pct(df['sig_site_name'].sum())}")
    print(f"  leet brand token     {pct(df['sig_leet'].sum())}")
    print(f"  repeated brand (3+)  {pct(df['sig_repeated_brand'].sum())}")
    print(f"  self-promotion       {pct((df['sig_self_promo'] > 0).sum())}")
    print(f"  commercial phrase    {pct((df['sig_commercial'] > 0).sum())}")
    print(f"  scam phrase          {pct((df['sig_scam'] > 0).sum())}")
    print(f"  URL / domain         {pct(df['sig_url'].sum())}")
    print(f"  contact (WA, phone)  {pct(df['sig_contact'].sum())}")
    print(f"  styled Unicode       {pct(df['sig_styled'].sum())}")
    print(f"  mixed script         {pct(df['sig_mixed_script'].sum())}")
    print(f"  invisible chars      {pct(df['sig_invisible'].sum())}")
    print(f"  any non-ASCII letter {pct(df['non_ascii_letters'].sum())}")
    print(f"  ambiguous word       {pct(df['ambiguous_word'].sum())}")

    print(f"\nCandidates (score >= 2): {pct((df['score'] >= 2).sum())}")
    cands = df[df["score"] >= 2]
    print(f"Unique candidate templates: {cands['template_id'].nunique()} "
          f"(copies of the same text count once)")
    print("Candidates by likely type (rough guess, not a label):")
    print("  " + ", ".join(f"{k}: {v}" for k, v in cands["likely_type"].value_counts().items()))
    print("\nCandidate score distribution:")
    bins = pd.cut(df["score"], [-0.1, 0.5, 1.5, 1.99, 3, 5, 100],
                  labels=["0", "1", "1.5", "2-3", "3-5", "5+"])
    print(bins.value_counts().sort_index().to_string())

    dup = df.groupby("template_id").size().sort_values(ascending=False)
    print(f"\nTemplates posted 3+ times: {(dup >= 3).sum()}  "
          f"(largest: {dup.iloc[0]} copies)")

    print("\nPer video: comments, replies, candidates (score>=2), of which judol-like")
    df["_cand"] = df["score"] >= 2
    df["_judol"] = df["_cand"] & (df["likely_type"] == "judol")
    per = df.groupby(["video_id", "channel_type"]).agg(
        comments=("comment_id", "count"), replies=("is_reply", "sum"),
        candidates=("_cand", "sum"), judol_like=("_judol", "sum"))
    print(per.to_string())

    # brand tokens seen 3+ times: shows only the token and its count, no comment text
    from collections import Counter
    counts = Counter(t for toks in df["brand_tokens"] for t in toks.split() if t)
    rep = [(t, c) for t, c in counts.most_common() if c >= 3][:15]
    if rep:
        print("\nRepeated site-like tokens (token: number of comments):")
        print("  " + ", ".join(f"{t}: {c}" for t, c in rep))

    if args.show:
        print(f"\n--- Top {args.show} by score (LOCAL ONLY, do not share the text) ---")
        for _, r in df.sort_values("score", ascending=False).head(args.show).iterrows():
            print(f"[{r['score']:.1f} {r['likely_type']}] {r['text'][:150]!r}")


if __name__ == "__main__":
    main()