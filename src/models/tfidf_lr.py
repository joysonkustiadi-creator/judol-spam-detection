"""Non-deep-learning reference: character n-gram TF-IDF + logistic regression.

Usage:
    python -m src.models.tfidf_lr                 # raw text
    python -m src.models.tfidf_lr --normalize     # with Unicode normalization (E3 reference)
"""
import argparse
import pickle

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.models.common import (EVAL_SETS, RESULTS_DIR, best_threshold, evaluate, load_split,
                               normalize, save_result, timer)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--train-source", default="both", choices=["both", "own", "santika"])
    args = ap.parse_args()
    prep = normalize if args.normalize else (lambda t: t)
    name = "tfidf_lr" + ("_norm" if args.normalize else "") + (
        "" if args.train_source == "both" else f"_{args.train_source}")

    xtr, ytr, _ = load_split("train", args.train_source)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                          lowercase=not args.normalize)
    clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=4.0)
    t = timer()
    clf.fit(vec.fit_transform([prep(x) for x in xtr]), ytr)
    train_time = t()

    probs = {}
    for s in EVAL_SETS:
        x, y, _ = load_split(s)
        t = timer()
        probs[s] = (y, clf.predict_proba(vec.transform([prep(v) for v in x]))[:, 1])
        if s == "test":
            infer_ms = t() / max(len(x), 1) * 1000
    thr = best_threshold(*probs["val"])
    result = {
        "model": name, "train_rows": int(len(ytr)), "train_spam": int(ytr.sum()),
        "threshold": thr, "train_time_s": round(train_time, 2),
        "inference_ms_per_comment": round(infer_ms, 3),
        "parameters": int(clf.coef_.size + 1), "features": len(vec.vocabulary_),
        "metrics": {s: evaluate(y, p, thr) for s, (y, p) in probs.items()},
    }
    save_result(name, result)
    RESULTS_DIR.joinpath("models").mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "models" / f"{name}.pkl", "wb") as f:
        pickle.dump({"vectorizer": vec, "model": clf, "threshold": thr,
                     "normalize": args.normalize}, f)
    m = result["metrics"]
    print(f"{name}: thr={thr:.3f} | test F1 {m['test']['f1']:.3f} P {m['test']['precision']:.3f} "
          f"R {m['test']['recall']:.3f} PR-AUC {m['test'].get('pr_auc', np.nan):.3f} | "
          f"held-out-site recall {m['test_heldout_site']['recall']:.3f} | "
          f"OOD FPR {m['test_ood'].get('false_positive_rate', np.nan):.3f}")


if __name__ == "__main__":
    main()
