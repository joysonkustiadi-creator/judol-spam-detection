"""Merge all human labels into one dataset file: data/processed/dataset_v1.csv

Usage:
    python -m src.labeling.merge_dataset

Inputs (all in data/labeling/, found automatically):
    pilot_<stamp>_annotator_A/B.xlsx, pilot_<stamp>_key.csv
    pilot_<stamp>_disagreements_reviewed.xlsx   (final pilot decisions; optional)
    main_<stamp>_annotator_A/B.xlsx,  main_<stamp>_key.csv
    data/raw/comments_*.csv                       (video, channel, publish time, reply info)

Rules:
  * Pilot: where A and B agree, that label. Where they differ, the reviewed decision:
    'your_decision' if filled ('ok' means the suggested label), otherwise 'final_label'.
    Pilot obfuscated flags were not labeled independently, so emoji-only 'invisible'
    flags are corrected automatically and the row is marked obf_checked = False.
  * Main: each item comes from the sheet it was assigned to (A, B, or both = A).
  * 'unsure' rows are kept in the file but excluded from training/evaluation later.

Output columns: uid, source, comment_id, video_id, channel_id, channel_type, pool,
labeled_in, label, obfuscated, technique, obf_checked, template_id, brand_tokens,
site (gambling site of a spam comment), note, is_reply, published_at, text
The output contains comment text: it is git-ignored and falls under the 30-day rule.
"""
import argparse
from pathlib import Path

import pandas as pd

from src.labeling.heuristics import brand_tokens, has_invisible, template_id

LAB = Path("data/labeling")
RAW = Path("data/raw")
OUT = Path("data/processed")


def read_sheet(path):
    df = pd.read_excel(path, sheet_name="label", dtype=str).fillna("")
    for c in ("label", "obfuscated", "technique"):
        df[c] = df[c].str.strip().str.lower()
    return df[["item_id", "text", "label", "obfuscated", "technique", "note"]]


def newest(pattern):
    found = sorted(LAB.glob(pattern))
    return found[-1] if found else None


def pilot_labels():
    key_path = newest("pilot_*_key.csv")
    if key_path is None:
        return pd.DataFrame()
    prefix = str(key_path)[: -len("_key.csv")]
    a = read_sheet(f"{prefix}_annotator_A.xlsx")
    b = read_sheet(f"{prefix}_annotator_B.xlsx")
    key = pd.read_csv(key_path, dtype=str)
    m = a.merge(b[["item_id", "label"]], on="item_id", suffixes=("", "_B"))

    reviewed = Path(f"{prefix}_disagreements_reviewed.xlsx")
    plain = Path(f"{prefix}_disagreements.xlsx")
    decisions = {}
    obf_decisions = {}
    src = reviewed if reviewed.exists() else (plain if plain.exists() else None)
    if src is not None:
        d = pd.read_excel(src, dtype=str).fillna("")
        for _, r in d.iterrows():
            yours = r.get("your_decision", "").strip().lower()
            if yours == "ok":
                lab = r.get("suggested_label", "") or r["final_label"]
                obf = r.get("suggested_obfuscated", "") or r.get("final_obfuscated", "")
            elif yours in ("spam", "legit", "unsure"):
                lab, obf = yours, r.get("final_obfuscated", "")
            else:
                lab, obf = r.get("final_label", ""), r.get("final_obfuscated", "")
            decisions[r["item_id"]] = lab.strip().lower()
            obf_decisions[r["item_id"]] = obf.strip().lower()

    unresolved = 0
    labels, obfs = [], []
    for _, r in m.iterrows():
        if r["label"] == r["label_B"]:
            lab = r["label"]
        else:
            lab = decisions.get(r["item_id"], "")
            unresolved += lab == ""
        labels.append(lab)
        obfs.append(obf_decisions.get(r["item_id"]) or r["obfuscated"])
    m["label"] = labels
    m["obfuscated"] = obfs
    # emoji-only "invisible" flags were a known pilot mistake
    fix = (m["technique"] == "invisible") & ~m["text"].apply(has_invisible)
    m.loc[fix, ["obfuscated", "technique"]] = ["no", ""]
    m["obf_checked"] = False
    m["labeled_in"] = "pilot"
    if unresolved:
        print(f"WARNING: {unresolved} pilot disagreements have no final decision yet "
              f"(fill the disagreements file); they are left without a label.")
    return m.merge(key, on="item_id", how="left")


def main_labels():
    key_path = newest("main_*_key.csv")
    if key_path is None:
        return pd.DataFrame()
    prefix = str(key_path)[: -len("_key.csv")]
    a = read_sheet(f"{prefix}_annotator_A.xlsx")
    b = read_sheet(f"{prefix}_annotator_B.xlsx")
    key = pd.read_csv(key_path, dtype=str)
    a_ids = set(key.loc[key["assigned_to"].isin(["A", "both"]), "item_id"])
    b_ids = set(key.loc[key["assigned_to"] == "B", "item_id"])
    m = pd.concat([a[a["item_id"].isin(a_ids)], b[b["item_id"].isin(b_ids)]])
    m["obf_checked"] = True
    m["labeled_in"] = "main"
    return m.merge(key, on="item_id", how="left")


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    parts = [p for p in (pilot_labels(), main_labels()) if len(p)]
    if not parts:
        raise SystemExit("No labeled batches found in data/labeling/.")
    df = pd.concat(parts, ignore_index=True)
    df["source"] = df["source"].fillna("own") if "source" in df else "own"
    df["pool"] = df["pool"].fillna("")

    # video, channel and timing details from the raw files (own data only)
    raw = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False)
                     for p in sorted(RAW.glob("comments_*.csv"))], ignore_index=True)
    raw = raw.drop_duplicates("comment_id")
    for col in ("channel_id", "published_at", "is_reply", "video_id", "channel_type"):
        if col not in raw:
            raw[col] = ""
    info = raw.set_index("comment_id")[["video_id", "channel_id", "channel_type",
                                        "published_at", "is_reply"]]
    own = df["source"] == "own"
    for col in info.columns:
        df[col] = df.get(col, "")
        df.loc[own, col] = df.loc[own, "comment_id"].map(info[col]).fillna(df.loc[own, col])

    # gambling site named in the annotators' note ("gambling site: X"), else from the text
    noted = df["note"].fillna("").str.extract(r"(?i)gambling site:\s*([^\s,;]+)")[0]
    from_text = df["text"].apply(lambda t: (sorted(brand_tokens(t)) or [""])[0])
    df["site"] = noted.fillna(from_text).str.lower()
    df.loc[df["label"] != "spam", "site"] = ""
    df["template_id"] = df["text"].apply(template_id)
    df["brand_tokens"] = df["text"].apply(lambda t: " ".join(sorted(brand_tokens(t))))
    df = df.drop_duplicates(["source", "comment_id"])
    df.insert(0, "uid", [f"U{i:05d}" for i in range(1, len(df) + 1)])

    cols = ["uid", "source", "comment_id", "video_id", "channel_id", "channel_type", "pool",
            "labeled_in", "label", "obfuscated", "technique", "obf_checked", "template_id",
            "brand_tokens", "site", "note", "is_reply", "published_at", "text"]
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "dataset_v1.csv"
    df[cols].to_csv(out, index=False, encoding="utf-8")

    print(f"Saved {len(df)} labeled comments to {out}\n")
    print(pd.crosstab([df["source"], df["labeled_in"]], df["label"]).to_string())
    print("\nSpam by pool (own data):")
    o = df[df["source"] == "own"]
    print(pd.crosstab(o["pool"], o["label"]).to_string())
    sites = df.loc[df["label"] == "spam", "site"]
    print(f"\nGambling sites among spam: {sites[sites != ''].nunique()} "
          f"(top: {', '.join(f'{k} {v}' for k, v in sites.value_counts().head(5).items())})")
    print(f"Videos with labels: {o['video_id'].nunique()} | "
          f"unique spam texts: {df.loc[df['label'] == 'spam', 'template_id'].nunique()}")
    missing = (o["video_id"].fillna("") == "").sum()
    if missing:
        print(f"WARNING: {missing} own comments could not be matched to a raw file.")


if __name__ == "__main__":
    main()
