"""Compare the two annotators' sheets: agreement, disagreements, prevalence.

Usage:
    python -m src.labeling.agreement --batch data/labeling/pilot_20261120_101500 \
        --minutes-a 95 --minutes-b 110

--batch is the common prefix of the *_annotator_A.xlsx, *_annotator_B.xlsx and *_key.csv files.
--minutes-a/-b (optional): time each person spent labeling, for comments-per-hour.

Outputs:
    <batch>_disagreements.xlsx   items to discuss, with columns for the final decision
                                 (contains comment text -> git-ignored, purged after 30 days)
    logs/<batch-name>_summary.md aggregate numbers only (safe to keep and commit)
"""
import argparse
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

LABELS = ["spam", "legit", "unsure"]
KAPPA_TARGET = 0.80


def read_sheet(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="label", dtype=str).fillna("")
    for col in ("label", "obfuscated", "technique"):
        df[col] = df[col].str.strip().str.lower()
    return df


def cohen_kappa(a, b) -> float:
    a, b = list(a), list(b)
    if not a:
        return float("nan")
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def check(df: pd.DataFrame, who: str) -> list:
    problems = []
    missing = df[df["label"] == ""]
    if len(missing):
        problems.append(f"{who}: {len(missing)} items without a label")
    bad = df[(df["label"] != "") & (~df["label"].isin(LABELS))]
    if len(bad):
        problems.append(f"{who}: {len(bad)} invalid labels ({sorted(bad['label'].unique())})")
    no_obf = df[(df["label"].isin(["spam", "legit"])) & (df["obfuscated"] == "")]
    if len(no_obf):
        problems.append(f"{who}: {len(no_obf)} labeled items with no obfuscated flag")
    return problems


def write_disagreements(dis: pd.DataFrame, path: Path):
    cols = ["item_id", "text", "label_A", "label_B", "obfuscated_A", "obfuscated_B",
            "note_A", "note_B"]
    out = dis[cols].copy()
    out["final_label"] = ""
    out["final_obfuscated"] = ""
    out["rule_added_to_guideline"] = ""
    out.to_excel(path, index=False, sheet_name="discuss")
    wb = load_workbook(path)
    ws = wb["discuss"]
    n = len(out) + 1
    for col, opts in (("I", ["spam", "legit", "unsure"]), ("J", ["yes", "no"])):
        dv = DataValidation(type="list", formula1='"' + ",".join(opts) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{n}")
    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.column_dimensions["B"].width = 70
    for row in ws.iter_rows(min_row=2, max_col=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--minutes-a", type=float)
    parser.add_argument("--minutes-b", type=float)
    args = parser.parse_args()

    prefix = Path(args.batch)
    a = read_sheet(Path(f"{prefix}_annotator_A.xlsx"))
    b = read_sheet(Path(f"{prefix}_annotator_B.xlsx"))
    key_path = Path(f"{prefix}_key.csv")
    if key_path.exists():
        key = pd.read_csv(key_path, dtype=str)
    else:  # e.g. an agreement recheck: no pools or channels, agreement only
        key = pd.DataFrame({"item_id": a["item_id"], "pool": "", "channel_type": ""})

    problems = check(a, "A") + check(b, "B")
    m = (a.merge(b, on="item_id", suffixes=("_A", "_B"))
           .rename(columns={"text_A": "text"})
           .merge(key, on="item_id"))
    both = m[(m["label_A"] != "") & (m["label_B"] != "")]

    binary = both[both["label_A"].isin(["spam", "legit"]) & both["label_B"].isin(["spam", "legit"])]
    k_binary = cohen_kappa(binary["label_A"], binary["label_B"])
    k_three = cohen_kappa(both["label_A"], both["label_B"])
    obf = both[both["obfuscated_A"].isin(["yes", "no"]) & both["obfuscated_B"].isin(["yes", "no"])]
    k_obf = cohen_kappa(obf["obfuscated_A"], obf["obfuscated_B"])
    raw_agree = (both["label_A"] == both["label_B"]).mean() if len(both) else float("nan")

    confusion = pd.crosstab(both["label_A"], both["label_B"],
                            rownames=["A"], colnames=["B"]).reindex(
        index=LABELS, columns=LABELS, fill_value=0)

    dis = both[(both["label_A"] != both["label_B"]) |
               (both["label_A"] == "unsure") |
               (both["obfuscated_A"] != both["obfuscated_B"])]
    dis_path = Path(f"{prefix}_disagreements.xlsx")
    write_disagreements(dis, dis_path)

    # Prevalence: random pool only, items both annotators labeled spam or legit identically.
    rnd = both[(both["pool"].fillna("") == "random") & (both["label_A"] == both["label_B"])
               & both["label_A"].isin(["spam", "legit"])]
    prev_all = (rnd["label_A"] == "spam").mean() if len(rnd) else float("nan")
    prev_by_type = (rnd.assign(spam=rnd["label_A"] == "spam")
                       .groupby("channel_type")["spam"].agg(["sum", "count"]))
    spam_by_pool = (both[both["label_A"] == both["label_B"]]
                    .assign(spam=lambda d: d["label_A"] == "spam")
                    .groupby("pool")["spam"].agg(["sum", "count"]))

    lines = [f"# Labeling summary: {prefix.name}", ""]
    if problems:
        lines += ["## Problems to fix first", ""] + [f"- {p}" for p in problems] + [""]
    lines += [
        "## Agreement", "",
        f"- Items labeled by both: {len(both)}",
        f"- Raw agreement (3 labels): {raw_agree:.3f}",
        f"- Cohen's kappa, spam vs legit (unsure excluded, n={len(binary)}): {k_binary:.3f}"
        f"  -> {'meets' if k_binary >= KAPPA_TARGET else 'BELOW'} target {KAPPA_TARGET}",
        f"- Cohen's kappa, 3 labels incl. unsure: {k_three:.3f}",
        f"- Cohen's kappa, obfuscated flag (n={len(obf)}): {k_obf:.3f}",
        f"- Unsure rate: A {(both['label_A'] == 'unsure').mean():.1%}, "
        f"B {(both['label_B'] == 'unsure').mean():.1%}",
        f"- Items to discuss: {len(dis)} (see {dis_path.name})", "",
        "Confusion (rows = A, columns = B):", "", "```", confusion.to_string(), "```", "",
        "## Spam prevalence (random pool, agreed labels only)", "",
        f"- Overall: {prev_all:.1%} of {len(rnd)} agreed random items",
        "", "```", prev_by_type.rename(columns={"sum": "spam", "count": "n"}).to_string(), "```", "",
        "## Agreed spam by pool (candidate pool is NOT representative)", "",
        "```", spam_by_pool.rename(columns={"sum": "spam", "count": "n"}).to_string(), "```", "",
    ]
    if args.minutes_a or args.minutes_b:
        lines += ["## Labeling speed", ""]
        for who, mins, df in (("A", args.minutes_a, a), ("B", args.minutes_b, b)):
            if mins:
                done = (df["label"] != "").sum()
                lines.append(f"- {who}: {done} items in {mins:.0f} min = {done / mins * 60:.0f} per hour")
        lines.append("")

    Path("logs").mkdir(exist_ok=True)
    summary_path = Path("logs") / f"{prefix.name}_summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
