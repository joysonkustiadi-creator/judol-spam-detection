"""Build the blind labeling sheets for the pilot (or any later batch).

Usage:
    python -m src.labeling.make_sheets --n-random 200 --n-candidate 100 --n-hard 0

Inputs : every CSV in data/raw/ (or --raw FILE ...)
Outputs (all git-ignored, in data/labeling/):
    <batch>_annotator_A.xlsx   sheet for annotator A (own random order)
    <batch>_annotator_B.xlsx   sheet for annotator B (own random order)
    <batch>_key.csv            hidden key: pool, video, channel type, template id,
                               heuristic signals. Annotators must NOT open it
                               until both sheets are finished.

Pools (see labeling guideline, Section 4):
    random     : uniform sample of all comments -> used for prevalence and fair evaluation
    candidate  : highest heuristic scores among the rest, max 3 per template
    hard_neg   : comments with ambiguous words (gacor, main, coba...) but low scores
"""
import argparse
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from src.collect.anonymize import anonymize_text
from src.labeling.heuristics import (
    INVISIBLE_CHARS, is_hard_negative_candidate, score_frame,
)

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/labeling")
LABELS = ["spam", "legit", "unsure"]
YES_NO = ["yes", "no"]
TECHNIQUES = ["lookalike", "styled_unicode", "symbols_spacing", "digit_swap",
              "invisible", "other"]
MAX_PER_TEMPLATE = 3

GUIDE_ROWS = [
    ("label", "spam = promotes online gambling; legit = everything else "
              "(incl. warnings, news, slang like 'gacor' for a good video, non-gambling ads, "
              "gibberish, emoji only, other languages); "
              "unsure = ONLY when there is a possible gambling signal but the intent is unclear."),
    ("rule A", "Brand drop: a comment that mentions a gambling site name is spam, even inside a "
               "normal, friendly sentence and even with no invitation or link."),
    ("rule B", "No gambling signal = legit, even if the comment makes no sense. "
               "Do not use unsure for comments that are merely unclear."),
    ("obfuscated", "yes if words are disguised: lookalike letters, styled Unicode, "
                   "symbols/spacing inside a word, digit swaps, or hidden characters INSIDE a word. "
                   "[ZW] next to an emoji does not count. Independent of the label. "
                   "Fill it yourself for every row."),
    ("technique", "Optional. Main obfuscation technique if obfuscated = yes."),
    ("note", "Free text: e.g. 'other spam: loan ad', or why you chose unsure."),
    ("text_visible", "Same text with invisible characters shown as [ZW]."),
    ("rules", "Label independently. Do not discuss items or look at the other sheet "
              "or the key file until both sheets are done. Never open links in comments."),
]


def show_invisible(text: str) -> str:
    return "".join("[ZW]" if ch in INVISIBLE_CHARS else ch for ch in text)


def load_raw(paths):
    frames = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    df = df[df["text"].str.strip() != ""]
    # re-apply the current anonymizer, so files collected with an older version
    # (e.g. before phone numbers were masked) are cleaned before anyone labels them
    df["text"] = df["text"].apply(anonymize_text)
    return df.drop_duplicates("comment_id").reset_index(drop=True)


def build_pools(df, n_random, n_candidate, n_hard, seed):
    df = score_frame(df)

    n_random = min(n_random, len(df))
    random_pool = df.sample(n=n_random, random_state=seed).assign(pool="random")
    rest = df.drop(random_pool.index)

    cand = (rest[rest["cand_score"] >= 2.0]
            .sample(frac=1, random_state=seed)
            .sort_values("cand_score", ascending=False, kind="stable")
            .groupby("template_id").head(MAX_PER_TEMPLATE)
            .head(n_candidate).assign(pool="candidate"))
    rest = rest.drop(cand.index)

    sig_cols = [c for c in rest.columns if c.startswith("sig_")]
    hard_mask = [is_hard_negative_candidate(t, s) for t, s in
                 zip(rest["text"], rest[sig_cols].to_dict("records"))]
    hard = (rest[hard_mask].sample(frac=1, random_state=seed)
            .groupby("template_id").head(MAX_PER_TEMPLATE)
            .head(n_hard).assign(pool="hard_neg"))

    items = pd.concat([random_pool, cand, hard]).reset_index(drop=True)
    items.insert(0, "item_id", [f"I{i:05d}" for i in range(1, len(items) + 1)])
    return items


def write_sheet(items, path, seed):
    order = items.sample(frac=1, random_state=seed)
    wb = Workbook()
    ws = wb.active
    ws.title = "label"
    headers = ["item_id", "text", "text_visible", "label", "obfuscated", "technique", "note"]
    ws.append(headers)
    for _, r in order.iterrows():
        ws.append([r["item_id"], r["text"], show_invisible(r["text"]), "", "", "", ""])

    n = len(order) + 1
    for col, options in (("D", LABELS), ("E", YES_NO), ("F", TECHNIQUES)):
        dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"',
                            allow_blank=True, showErrorMessage=True,
                            errorTitle="Invalid value", error="Pick a value from the list.")
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{n}")

    widths = {"A": 10, "B": 70, "C": 40, "D": 11, "E": 12, "F": 17, "G": 35}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    header_fill = PatternFill("solid", fgColor="DDDDDD")
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
    for row in ws.iter_rows(min_row=2, max_col=3):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "D2"

    guide = wb.create_sheet("guide")
    guide.append(["field", "how to fill"])
    for row in GUIDE_ROWS:
        guide.append(list(row))
    guide.column_dimensions["A"].width = 14
    guide.column_dimensions["B"].width = 110
    for row in guide.iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", nargs="*", help="raw CSV files (default: all in data/raw)")
    parser.add_argument("--n-random", type=int, default=200)
    parser.add_argument("--n-candidate", type=int, default=100)
    parser.add_argument("--n-hard", type=int, default=0)
    parser.add_argument("--batch", default="pilot", help="name prefix for output files")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    paths = [Path(p) for p in args.raw] if args.raw else sorted(RAW_DIR.glob("comments_*.csv"))
    if not paths:
        raise SystemExit("No raw files found. Run the collector first.")
    # Name outputs after the OLDEST source file, so purge_expired deletes the
    # sheets on the same date as the raw data they contain.
    stamp = min(p.stem.replace("comments_", "") for p in paths)

    df = load_raw(paths)
    items = build_pools(df, args.n_random, args.n_candidate, args.n_hard, args.seed)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prefix = OUT_DIR / f"{args.batch}_{stamp}"
    write_sheet(items, f"{prefix}_annotator_A.xlsx", seed=args.seed + 1)
    write_sheet(items, f"{prefix}_annotator_B.xlsx", seed=args.seed + 2)
    key_cols = ["item_id", "comment_id", "pool", "video_id", "channel_type", "is_reply",
                "template_id", "dup_count", "author_hash", "cand_score",
                "brand_tokens", "sig_terms", "sig_invite", "sig_site_name", "sig_leet",
                "sig_styled", "sig_mixed_script", "sig_invisible", "sig_repeated_brand",
                "sig_self_promo", "sig_commercial", "sig_scam", "sig_url", "sig_contact",
                "likely_type"]
    items[key_cols].to_csv(f"{prefix}_key.csv", index=False)

    print(f"Loaded {len(df)} unique comments from {len(paths)} file(s).")
    print(items["pool"].value_counts().to_string())
    if (items["pool"] == "candidate").sum() < args.n_candidate:
        print("Note: fewer candidates than requested; collect more videos or lower --n-candidate.")
    print(f"\nWrote {prefix}_annotator_A.xlsx, _annotator_B.xlsx and _key.csv")


if __name__ == "__main__":
    main()
