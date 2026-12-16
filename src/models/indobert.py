"""E1: fine-tune IndoBERT (Wilie et al., 2020) for spam vs legit. Needs a GPU -> run on Kaggle
(see notebooks/indobert_kaggle.ipynb). Writes results/<name>.json in the same format as
char_cnn.py, so `python -m src.models.analyze` puts it in the comparison table.

Usage (on Kaggle):
    python -m src.models.indobert                    # E1 baseline, raw text
    python -m src.models.indobert --augment          # E2 with IndoBERT
    python -m src.models.indobert --normalize        # E3 with IndoBERT
    python -m src.models.indobert --save-model       # also keep the best checkpoint for the app

Settings: indobenchmark/indobert-base-p1, max 128 tokens, batch 32, AdamW lr 2e-5,
weight decay 0.01, linear warm-up 10%, 5 epochs, best epoch chosen on validation PR-AUC,
class-weighted cross-entropy, fp16 when a GPU is present. 3 seeds by default.
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from src.models.common import (EVAL_SETS, RESULTS_DIR, augment, best_threshold, evaluate,
                               load_split, normalize, save_result)

MODEL_NAME = "indobenchmark/indobert-base-p1"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def encode(tok, texts, max_len):
    return tok(texts, truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")


def predict(model, enc, bs=128):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(DEV, enabled=DEV == "cuda"):
        for i in range(0, len(enc["input_ids"]), bs):
            batch = {k: v[i:i + bs].to(DEV) for k, v in enc.items()}
            out.append(torch.softmax(model(**batch).logits.float(), -1)[:, 1].cpu())
    return torch.cat(out).numpy()


def unk_rate(tok, texts):
    ids = tok(texts, truncation=True, max_length=128)["input_ids"]
    flat = [i for seq in ids for i in seq[1:-1]]
    return float(np.mean([i == tok.unk_token_id for i in flat])) if flat else 0.0


def run(args, seed, tok):
    torch.manual_seed(seed); np.random.seed(seed)
    prep = normalize if args.normalize else (lambda t: t)
    xtr, ytr, ftr = load_split("train", args.train_source)
    if args.augment:
        xtr, ytr = augment(xtr, ytr, ftr, seed=seed)
    xtr = [prep(t) for t in xtr]
    enc_tr = encode(tok, xtr, args.max_len)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    evals = {}
    for s in EVAL_SETS:
        x, y, _ = load_split(s)
        evals[s] = (encode(tok, [prep(t) for t in x], args.max_len), y)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(DEV)
    w = torch.tensor([1.0, (len(ytr) - ytr.sum()) / max(ytr.sum(), 1)], dtype=torch.float32, device=DEV)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * int(np.ceil(len(ytr) / args.batch))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    enc_v, yv = evals["val"]
    history, best, best_state = [], -1, None
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(ytr))
        tot = 0.0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            batch = {k: v[idx].to(DEV) for k, v in enc_tr.items()}
            opt.zero_grad()
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                loss = loss_fn(model(**batch).logits.float(), ytr_t[idx].to(DEV))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(idx)
        ptr, pv = predict(model, enc_tr), predict(model, enc_v)
        pvt = torch.tensor(np.stack([1 - pv, pv], 1)).clamp(1e-6, 1).log()
        vloss = nn.NLLLoss(weight=w.cpu())(pvt, torch.tensor(yv)).item()
        rec = {"epoch": epoch, "train_loss": tot / len(ytr), "val_loss": vloss,
               "train_f1": f1_score(ytr, ptr >= 0.5), "val_f1": f1_score(yv, pv >= 0.5),
               "train_pr_auc": average_precision_score(ytr, ptr),
               "val_pr_auc": average_precision_score(yv, pv)}
        history.append({k: round(float(v), 4) for k, v in rec.items()})
        print(f"  seed {seed} epoch {epoch}: " + ", ".join(f"{k} {v:.3f}" for k, v in rec.items() if k != "epoch"))
        if rec["val_pr_auc"] > best:
            best = rec["val_pr_auc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    probs = {s: (y, predict(model, enc)) for s, (enc, y) in evals.items()}
    thr = best_threshold(*probs["val"])
    # latency: one comment at a time, 200 test comments, including tokenization
    xt, _, _ = load_split("test")
    sample = [prep(t) for t in xt[:200]]
    t1 = time.perf_counter()
    for t in sample:
        predict(model, encode(tok, [t], args.max_len), bs=1)
    infer_ms = (time.perf_counter() - t1) / len(sample) * 1000
    n_params = sum(p.numel() for p in model.parameters())
    return model, thr, {
        "seed": seed, "epochs_run": len(history),
        "best_epoch": int(np.argmax([h["val_pr_auc"] for h in history]) + 1),
        "threshold": thr, "train_time_s": round(train_time, 1), "device": DEV,
        "inference_ms_per_comment": round(infer_ms, 3), "parameters": int(n_params),
        "size_mb": round(n_params * 4 / 1e6, 1), "train_rows": int(len(ytr)),
        "train_spam": int(ytr.sum()), "unk_rate_test": round(unk_rate(tok, [prep(t) for t in xt]), 4),
        "history": history, "metrics": {s: evaluate(y, p, thr) for s, (y, p) in probs.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--train-source", default="both", choices=["both", "own", "santika"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--save-model", action="store_true")
    args = ap.parse_args()
    name = "indobert" + ("_aug" if args.augment else "") + ("_norm" if args.normalize else "") + (
        "" if args.train_source == "both" else f"_{args.train_source}")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    runs, best_run = [], None
    for seed in args.seeds:
        model, thr, r = run(args, seed, tok)
        runs.append(r)
        m = r["metrics"]
        print(f"{name} seed {seed}: test F1 {m['test']['f1']:.3f} PR-AUC {m['test']['pr_auc']:.3f} | "
              f"held-out recall {m['test_heldout_site']['recall']:.3f} | OOD FPR "
              f"{m['test_ood']['false_positive_rate']:.3f} | [UNK] rate {r['unk_rate_test']:.3f}")
        if best_run is None or m["val"]["pr_auc"] > best_run[2]["metrics"]["val"]["pr_auc"]:
            best_run = (model, thr, r)
        else:
            del model
        torch.cuda.empty_cache()

    def agg(split, key):
        vals = [r["metrics"][split].get(key) for r in runs if r["metrics"][split].get(key) is not None]
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)} if vals else None

    summary = {s: {k: agg(s, k) for k in ("precision", "recall", "f1", "pr_auc",
                                          "false_positive_rate", "precision_at_50")} for s in EVAL_SETS}
    save_result(name, {"model": name, "config": vars(args), "summary": summary, "runs": runs})
    if args.save_model:
        out = RESULTS_DIR / "models" / name
        best_run[0].save_pretrained(out); tok.save_pretrained(out)
        (out / "threshold.txt").write_text(f"{best_run[1]}\n{int(args.normalize)}\n")
    print(f"{name} mean test F1 {summary['test']['f1']['mean']:.3f} ± {summary['test']['f1']['std']:.3f}")


if __name__ == "__main__":
    main()
