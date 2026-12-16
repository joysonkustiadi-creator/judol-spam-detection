"""Split dataset_v1.csv into train / validation / test plus two special test sets.

Usage:
    python -m src.labeling.split_dataset
    python -m src.labeling.split_dataset --heldout-sites site_a site_b site_c

By default the held-out sites are read from configs/heldout_sites.txt (one per line). That
file is kept out of git so real gambling site names are not published.

Rules (decided in the proposal):
  * 'unsure' rows are left out of every split.
  * test_ood   : own comments from videos that are NOT Mobile Legends / MPL
                 (configs/video_domains.csv). Tests other games, news, entertainment.
  * test_heldout_site : every comment (own or Santika) naming a held-out gambling site.
                 Those sites never appear in train or validation, so this tests whether the
                 model recognises gambling promotion for a site it has never seen.
  * train / val / test : the remaining own comments, split BY VIDEO (a video's comments
                 all go to one split), aiming at --ratios of the rows and of the spam.
                 Videos listed in --force-train always go to train.
  * Santika rows (no video information) go to train only.
  * Leakage guard: a training comment whose text (template) also appears in any evaluation
    set is removed from train (and val/test copies of each other from val), and reported.

Outputs:
    data/processed/splits/{train,val,test,test_heldout_site,test_ood}.csv  (contain text)
    logs/split_summary.md  (counts only; safe to keep and commit)
"""
import argparse
import random
from pathlib import Path

import pandas as pd

DATA = Path("data/processed/dataset_v1.csv")
OUT = Path("data/processed/splits")
DOMAINS = Path("configs/video_domains.csv")
HELDOUT_FILE = Path("configs/heldout_sites.txt")
SPLITS = ["train", "val", "test"]


def assign_videos(own, ratios, force_train, seed):
    """Greedy: biggest spam videos first, each to the split furthest below its targets."""
    per_video = own.groupby("video_id").agg(rows=("label", "size"),
                                           spam=("label", lambda s: (s == "spam").sum()))
    total_rows, total_spam = per_video["rows"].sum(), max(per_video["spam"].sum(), 1)
    target = dict(zip(SPLITS, ratios))
    got = {s: {"rows": 0, "spam": 0} for s in SPLITS}
    assignment = {}
    for v in force_train:
        if v in per_video.index:
            assignment[v] = "train"
            got["train"]["rows"] += per_video.at[v, "rows"]
            got["train"]["spam"] += per_video.at[v, "spam"]
    rest = per_video.drop([v for v in assignment], errors="ignore")
    order = list(rest.index)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda v: -rest.at[v, "spam"])  # stable: random among equal spam counts

    def deficit(s):
        spam_gap = target[s] - got[s]["spam"] / total_spam
        row_gap = target[s] - got[s]["rows"] / total_rows
        return 0.6 * spam_gap + 0.4 * row_gap

    for v in order:
        s = max(SPLITS, key=deficit)
        assignment[v] = s
        got[s]["rows"] += rest.at[v, "rows"]
        got[s]["spam"] += rest.at[v, "spam"]
    return assignment


def summarize(name, df):
    spam = (df["label"] == "spam").sum()
    return (f"| {name} | {len(df)} | {spam} | {len(df) - spam} | "
            f"{df['video_id'].replace('', pd.NA).nunique()} | "
            f"{(df['source'] == 'santika').sum()} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--heldout-sites", nargs="*", default=None,
                        help="default: the sites listed in configs/heldout_sites.txt")
    parser.add_argument("--force-train", nargs="*", default=["ePRKbd3lmeY"])
    parser.add_argument("--ratios", nargs=3, type=float, default=[0.6, 0.2, 0.2])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    df = df[df["label"].isin(["spam", "legit"])].copy()
    sites = args.heldout_sites
    if sites is None:
        if not HELDOUT_FILE.exists():
            raise SystemExit(f"{HELDOUT_FILE} not found: create it (one site per line) "
                             "or pass --heldout-sites.")
        sites = [l.strip() for l in HELDOUT_FILE.read_text(encoding="utf-8").splitlines()
                 if l.strip() and not l.lstrip().startswith("#")]
    heldout = {s.lower() for s in sites}

    # 1. held-out sites: any comment whose site or brand tokens name one of them
    def names_heldout(r):
        toks = set(r["brand_tokens"].split()) | {r["site"]}
        return bool(toks & heldout)

    is_heldout = df.apply(names_heldout, axis=1)
    test_heldout = df[is_heldout]
    df = df[~is_heldout]

    # 2. out-of-domain videos (own data)
    domains = pd.read_csv(DOMAINS, dtype=str) if DOMAINS.exists() else pd.DataFrame(columns=["video_id", "domain"])
    ood_videos = set(domains.loc[domains["domain"] != "mlbb", "video_id"])
    own = df[df["source"] == "own"]
    test_ood = own[own["video_id"].isin(ood_videos)]
    own = own[~own["video_id"].isin(ood_videos)]

    # 3. train / val / test by video
    assignment = assign_videos(own, args.ratios, args.force_train, args.seed)
    own = own.assign(split=own["video_id"].map(assignment))
    parts = {s: own[own["split"] == s].drop(columns="split") for s in SPLITS}
    santika = df[df["source"] == "santika"]
    parts["train"] = pd.concat([parts["train"], santika])

    # 4. leakage guard: a text that appears in any evaluation set is dropped from TRAIN,
    #    so the evaluation sets stay representative and the model never trains on them.
    eval_templates = (set(parts["val"]["template_id"]) | set(parts["test"]["template_id"])
                      | set(test_ood["template_id"]) | set(test_heldout["template_id"]))
    mask = parts["train"]["template_id"].isin(eval_templates)
    removed = {"train": int(mask.sum())}
    parts["train"] = parts["train"][~mask]
    # val and test must not share texts either (drop the copy from val)
    mask = parts["val"]["template_id"].isin(set(parts["test"]["template_id"]))
    removed["val"] = int(mask.sum())
    parts["val"] = parts["val"][~mask]

    parts["test_heldout_site"] = test_heldout
    parts["test_ood"] = test_ood
    OUT.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        part.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8")

    lines = ["# Dataset split summary", "",
             f"Held-out sites: {len(heldout)} (names kept out of git)  |  forced to train: "
             f"{', '.join(args.force_train)}  |  ratios {args.ratios}  |  seed {args.seed}", "",
             "| Split | Rows | Spam | Legit | Videos | From Santika |",
             "| --- | --- | --- | --- | --- | --- |"]
    lines += [summarize(n, p) for n, p in parts.items()]
    lines += ["", "Removed as copies of an evaluation text (leakage guard): "
              + ", ".join(f"{k} {v}" for k, v in removed.items()), ""]
    vids = pd.Series(assignment).value_counts()
    lines.append("Own in-domain videos per split: "
                 + ", ".join(f"{s} {vids.get(s, 0)}" for s in SPLITS))
    Path("logs").mkdir(exist_ok=True)
    Path("logs/split_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved splits to {OUT}/ and the summary to logs/split_summary.md")


if __name__ == "__main__":
    main()
