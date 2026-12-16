"""Collect every results/*.json into one comparison table, draw learning curves and run the
error analysis for the main models.

Usage:  python -m src.models.analyze

Writes (safe to commit, no comment text):
    results/summary.md               comparison table (all experiments)
    results/error_analysis.md        error counts by obfuscation technique / pool / domain
    results/figures/*.png            learning curves, PR curves
Writes (NOT for git, contains comment text):
    data/processed/error_examples.csv
"""
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve

from src.models.char_cnn import CharCNN, MAX_LEN, predict
from src.models.common import EVAL_SETS, RESULTS_DIR, load_split, normalize

FIG = RESULTS_DIR / "figures"
ROWS = [  # (experiment, run name, description)
    ("Reference", "tfidf_lr", "TF-IDF char 2-5 + LR, raw text, own+Santika"),
    ("Baseline", "char_cnn", "char-CNN, raw text, own+Santika"),
    ("E1", "indobert", "IndoBERT fine-tuned, raw text, own+Santika"),
    ("E2", "char_cnn_aug", "char-CNN + obfuscation augmentation"),
    ("E2", "indobert_aug", "IndoBERT + obfuscation augmentation"),
    ("E3", "tfidf_lr_norm", "TF-IDF + LR, normalized text"),
    ("E3", "char_cnn_norm", "char-CNN, normalized text"),
    ("E3", "indobert_norm", "IndoBERT, normalized text"),
    ("E4", "tfidf_lr_own", "TF-IDF + LR, own data only"),
    ("E4", "tfidf_lr_santika", "TF-IDF + LR, Santika only"),
    ("E4", "char_cnn_own", "char-CNN, own data only"),
    ("E4", "char_cnn_santika", "char-CNN, Santika only"),
]


def fmt(v, std=None):
    if v is None:
        return "–"
    return f"{v:.3f}" + (f" ± {std:.3f}" if std is not None else "")


def metric(d, split, key):
    """Return (mean, std) whether the json holds one run or several seeds."""
    if "summary" in d:
        s = d["summary"][split].get(key)
        return (s["mean"], s["std"]) if s else (None, None)
    return d["metrics"][split].get(key), None


def table():
    lines = ["| Exp | Model | Test P | Test R | Test F1 | Test PR-AUC | P@50 | Held-out-site recall "
             "| OOD FPR | Params | Train s | ms/comment |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for exp, name, desc in ROWS:
        f = RESULTS_DIR / f"{name}.json"
        if not f.exists():
            lines.append(f"| {exp} | {desc} | not run yet |" + " |" * 10)
            continue
        d = json.loads(f.read_text())
        r0 = d["runs"][0] if "runs" in d else d
        train_s = np.mean([r["train_time_s"] for r in d["runs"]]) if "runs" in d else d["train_time_s"]
        cells = [fmt(*metric(d, "test", k)) for k in ("precision", "recall", "f1", "pr_auc", "precision_at_50")]
        cells += [fmt(*metric(d, "test_heldout_site", "recall")), fmt(*metric(d, "test_ood", "false_positive_rate"))]
        cells += [f"{r0.get('parameters', 0):,}", f"{train_s:.0f}", f"{r0['inference_ms_per_comment']:.2f}"]
        lines.append(f"| {exp} | {desc} | " + " | ".join(cells) + " |")
    note = ("\nchar-CNN rows: mean ± std over 5 seeds; IndoBERT rows: 3 seeds (GPU budget). Threshold for every model is "
            "picked on the validation set (max F1), then frozen. Held-out-site set is all spam, "
            "so only recall is defined. OOD = non-MLBB videos "
            f"({int(load_split('test_ood')[1].sum())} spam / {int((load_split('test_ood')[1] == 0).sum())} legit).\n")
    (RESULTS_DIR / "summary.md").write_text("# Results\n\n" + "\n".join(lines) + "\n" + note)


def curves():
    FIG.mkdir(parents=True, exist_ok=True)
    for name in ("char_cnn", "char_cnn_aug", "char_cnn_norm", "indobert", "indobert_norm"):
        f = RESULTS_DIR / f"{name}.json"
        if not f.exists():
            continue
        h = json.loads(f.read_text())["runs"][0]["history"]
        ep = [x["epoch"] for x in h]
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
        ax[0].plot(ep, [x["train_loss"] for x in h], label="train")
        ax[0].plot(ep, [x["val_loss"] for x in h], label="val")
        ax[0].set_title(f"{name}: loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
        ax[1].plot(ep, [x["train_pr_auc"] for x in h], label="train")
        ax[1].plot(ep, [x["val_pr_auc"] for x in h], label="val")
        ax[1].set_title(f"{name}: PR-AUC"); ax[1].set_xlabel("epoch"); ax[1].legend()
        fig.tight_layout(); fig.savefig(FIG / f"curve_{name}.png", dpi=150); plt.close(fig)


def load_tfidf(name):
    with open(RESULTS_DIR / "models" / f"{name}.pkl", "rb") as fh:
        obj = pickle.load(fh)
    prep = normalize if obj.get("normalize") else (lambda t: t)
    vec, clf = obj["vectorizer"], obj["model"]
    return lambda texts: clf.predict_proba(vec.transform([prep(t) for t in texts]))[:, 1], obj["threshold"]


def load_cnn(name):
    ck = torch.load(RESULTS_DIR / "models" / f"{name}.pt", weights_only=False)
    stoi = {c: i for i, c in enumerate(ck["itos"])}
    model = CharCNN(len(ck["itos"])); model.load_state_dict(ck["state_dict"])
    prep = normalize if ck["normalize"] else (lambda t: t)

    def score(texts):
        X = np.zeros((len(texts), MAX_LEN), dtype=np.int64)
        for i, t in enumerate(texts):
            ids = [stoi.get(c, 1) for c in prep(t)[:MAX_LEN]]
            X[i, :len(ids)] = ids
        return predict(model, torch.from_numpy(X))
    return score, ck["threshold"]


def load_bert(name):
    """Saved IndoBERT checkpoint (results/models/<name>/), CPU inference."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = RESULTS_DIR / "models" / name
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()
    thr, norm = (path / "threshold.txt").read_text().split()
    prep = normalize if norm == "1" else (lambda t: t)

    def score(texts):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 32):
                enc = tok([prep(t) for t in texts[i:i + 32]], truncation=True, max_length=128,
                          padding=True, return_tensors="pt")
                out.append(torch.softmax(model(**enc).logits, -1)[:, 1])
        return torch.cat(out).numpy()
    return score, float(thr)


MAIN_MODELS = [("tfidf_lr", load_tfidf), ("char_cnn", load_cnn), ("char_cnn_norm", load_cnn),
               ("indobert_norm", load_bert)]


def available(models):
    return [(n, f) for n, f in models
            if (RESULTS_DIR / "models" / n).exists() or (RESULTS_DIR / "models" / f"{n}.pt").exists()
            or (RESULTS_DIR / "models" / f"{n}.pkl").exists()]


def errors():
    out, examples = ["# Error analysis (test + held-out-site + OOD)\n"], []
    pr = {}
    for name, loader in available(MAIN_MODELS):
        score, thr = loader(name)
        out.append(f"\n## {name} (threshold {thr:.3f})\n")
        for split in ("test", "test_heldout_site", "test_ood"):
            x, y, df = load_split(split)
            p = score(x)
            if split == "test":
                pr[name] = (y, p)
            df = df.assign(prob=p, pred=(p >= thr).astype(int), y=y)
            fn, fp = df[(df.y == 1) & (df.pred == 0)], df[(df.y == 0) & (df.pred == 1)]
            spam = df[df.y == 1]
            out.append(f"**{split}**: {len(fn)} missed spam of {len(spam)}, {len(fp)} false alarms of {int((df.y == 0).sum())}\n")
            if len(spam):
                tech = spam.assign(technique=spam.technique.replace("", "none"))
                g = tech.groupby("technique").agg(spam=("y", "size"), missed=("pred", lambda s: int((s == 0).sum())))
                g["recall"] = (1 - g.missed / g.spam).round(3)
                out.append("Recall by obfuscation technique:\n\n" + g.sort_values("spam", ascending=False).to_markdown() + "\n")
            if len(fp):
                out.append("False alarms by pool: " + ", ".join(f"{k} {v}" for k, v in fp.pool.value_counts().items()) + "\n")
            for kind, part in (("missed_spam", fn), ("false_alarm", fp)):
                for _, r in part.iterrows():
                    examples.append({"model": name, "split": split, "error": kind, "prob": round(r.prob, 3),
                                     "technique": r.technique, "pool": r.pool, "uid": r.uid, "text": r.text})
    pd.DataFrame(examples).to_csv("data/processed/error_examples.csv", index=False)
    (RESULTS_DIR / "error_analysis.md").write_text("\n".join(out))

    fig, ax = plt.subplots(figsize=(4.5, 4))
    for name, (y, p) in pr.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, label=name)
    ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_title("Test set PR curves"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "pr_curves_test.png", dpi=150); plt.close(fig)


def bootstrap(n=2000, seed=0):
    """Paired bootstrap of test F1 for the saved main models (95% intervals), plus the
    difference of each model to the first one in the list."""
    from sklearn.metrics import f1_score
    x, y, _ = load_split("test")
    models = [(m, f) for m, f in available(MAIN_MODELS) if m != "char_cnn_norm"]
    models.sort(key=lambda t: t[0] != "indobert_norm")          # IndoBERT first when present
    preds = {}
    for name, loader in models:
        score, thr = loader(name)
        preds[name] = (score(x) >= thr).astype(int)
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n)]
    f1s = {m: np.array([f1_score(y[i], p[i]) for i in idx]) for m, p in preds.items()}
    ci = lambda v: f"{np.percentile(v, 2.5):.3f} to {np.percentile(v, 97.5):.3f}"
    first = models[0][0]
    lines = [f"# Paired bootstrap, test F1 ({n} resamples, saved models)\n"]
    for m in preds:
        lines.append(f"- {m}: {f1_score(y, preds[m]):.3f} (95% CI {ci(f1s[m])})")
    for m in list(preds)[1:]:
        d = f1s[first] - f1s[m]
        lines.append(f"- difference {first} - {m}: 95% CI {ci(d)}; share of resamples <= 0: {np.mean(d <= 0):.3f}")
    (RESULTS_DIR / "bootstrap.md").write_text("\n".join(lines) + "\n")


def cpu_latency(name="indobert_norm", n=100):
    """Single-comment CPU latency of the saved IndoBERT (what the app experiences on a laptop)."""
    import time
    if not (RESULTS_DIR / "models" / name).exists():
        return
    score, _ = load_bert(name)
    x, _, _ = load_split("test")
    score(x[:5])
    t = time.perf_counter()
    for c in x[:n]:
        score([c])
    ms = (time.perf_counter() - t) / n * 1000
    (RESULTS_DIR / f"{name}_cpu_latency.txt").write_text(
        f"{name}: {ms:.1f} ms per comment, batch 1, CPU threads {torch.get_num_threads()}\n")


if __name__ == "__main__":
    table(); curves(); errors(); bootstrap(); cpu_latency()
    print((RESULTS_DIR / "summary.md").read_text())
