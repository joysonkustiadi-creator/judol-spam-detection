"""Deep learning baseline: character-level CNN trained from scratch (Zhang et al., 2015 style).

Usage:
    python -m src.models.char_cnn                          # baseline (raw text, both sources)
    python -m src.models.char_cnn --augment                # E2: obfuscation augmentation
    python -m src.models.char_cnn --normalize              # E3: Unicode normalization
    python -m src.models.char_cnn --train-source own       # E4: training data source
    python -m src.models.char_cnn --seeds 1 2 3            # repeat with several seeds

Architecture: character embedding (64) -> parallel 1-D convolutions (kernel 3/5/7, 128 filters
each, ReLU) -> global max pooling -> dropout 0.5 -> linear -> one logit (spam).
Loss: binary cross-entropy with positive-class weight (legit/spam ratio in training data).
Optimizer: AdamW, lr 1e-3, weight decay 1e-4, batch 64, up to 30 epochs, early stopping on
validation PR-AUC (patience 5). Characters are kept as written (raw Unicode), max 256 chars.
"""
import argparse
import json
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

from src.models.common import (EVAL_SETS, RESULTS_DIR, augment, best_threshold, evaluate,
                               load_split, normalize, save_result, timer)
from sklearn.metrics import average_precision_score, f1_score

MAX_LEN = 256


class Vocab:
    def __init__(self, texts, min_count=2):
        c = Counter(ch for t in texts for ch in t)
        self.itos = ["<pad>", "<unk>"] + sorted(ch for ch, n in c.items() if n >= min_count)
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}

    def encode(self, texts):
        out = np.zeros((len(texts), MAX_LEN), dtype=np.int64)
        for i, t in enumerate(texts):
            ids = [self.stoi.get(ch, 1) for ch in t[:MAX_LEN]]
            out[i, :len(ids)] = ids
        return torch.from_numpy(out)


class CharCNN(nn.Module):
    def __init__(self, vocab_size, emb=64, filters=128, kernels=(3, 5, 7), dropout=0.5):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb, filters, k, padding=k // 2) for k in kernels])
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(filters * len(kernels), 1)

    def forward(self, x):
        e = self.emb(x).transpose(1, 2)                     # (B, emb, L)
        h = [torch.relu(c(e)).max(dim=2).values for c in self.convs]
        return self.out(self.drop(torch.cat(h, dim=1))).squeeze(1)


def predict(model, X, bs=256):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(model(X[i:i + bs])))
    return torch.cat(out).numpy()


def run(args, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    prep = normalize if args.normalize else (lambda t: t)
    xtr, ytr, ftr = load_split("train", args.train_source)
    if args.augment:
        xtr, ytr = augment(xtr, ytr, ftr, seed=seed)
    xtr = [prep(t) for t in xtr]
    vocab = Vocab(xtr)
    Xtr, Ytr = vocab.encode(xtr), torch.tensor(ytr, dtype=torch.float32)
    evals = {}
    for s in EVAL_SETS:
        x, y, _ = load_split(s)
        evals[s] = (vocab.encode([prep(t) for t in x]), y)

    model = CharCNN(len(vocab.itos))
    pos_weight = torch.tensor((len(ytr) - ytr.sum()) / max(ytr.sum(), 1), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    Xv, yv = evals["val"]
    history, best, best_state, wait = [], -1, None, 0
    t_train = timer()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), Ytr[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        ptr = predict(model, Xtr)
        pv = predict(model, Xv)
        with torch.no_grad():
            vloss = loss_fn(torch.logit(torch.tensor(pv).clamp(1e-6, 1 - 1e-6)),
                            torch.tensor(yv, dtype=torch.float32)).item()
        rec = {"epoch": epoch, "train_loss": tot / len(Xtr), "val_loss": vloss,
               "train_f1": f1_score(ytr, (ptr >= 0.5).astype(int)),
               "val_f1": f1_score(yv, (pv >= 0.5).astype(int)),
               "train_pr_auc": average_precision_score(ytr, ptr),
               "val_pr_auc": average_precision_score(yv, pv)}
        history.append({k: round(float(v), 4) for k, v in rec.items()})
        if rec["val_pr_auc"] > best:
            best, wait = rec["val_pr_auc"], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= args.patience:
                break
    train_time = t_train()
    model.load_state_dict(best_state)
    probs = {s: (y, predict(model, X)) for s, (X, y) in evals.items()}
    thr = best_threshold(*probs["val"])
    Xt = evals["test"][0]
    t_inf = timer()
    predict(model, Xt, bs=1) if len(Xt) <= 400 else predict(model, Xt[:400], bs=1)
    infer_ms = t_inf() / min(len(Xt), 400) * 1000
    n_params = sum(p.numel() for p in model.parameters())
    return model, vocab, thr, {
        "seed": seed, "epochs_run": len(history),
        "best_epoch": int(np.argmax([h["val_pr_auc"] for h in history]) + 1),
        "threshold": thr, "train_time_s": round(train_time, 1),
        "inference_ms_per_comment": round(infer_ms, 3), "parameters": int(n_params),
        "size_mb": round(n_params * 4 / 1e6, 2), "train_rows": int(len(ytr)),
        "train_spam": int(ytr.sum()), "history": history,
        "metrics": {s: evaluate(y, p, thr) for s, (y, p) in probs.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--train-source", default="both", choices=["both", "own", "santika"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    torch.set_num_threads(max(torch.get_num_threads(), 1))
    name = "char_cnn" + ("_aug" if args.augment else "") + ("_norm" if args.normalize else "") + (
        "" if args.train_source == "both" else f"_{args.train_source}")

    runs, best_run = [], None
    for seed in args.seeds:
        model, vocab, thr, r = run(args, seed)
        runs.append(r)
        m = r["metrics"]
        print(f"{name} seed {seed}: epochs {r['epochs_run']} | test F1 {m['test']['f1']:.3f} "
              f"PR-AUC {m['test'].get('pr_auc', float('nan')):.3f} | held-out recall "
              f"{m['test_heldout_site']['recall']:.3f} | OOD FPR "
              f"{m['test_ood'].get('false_positive_rate', float('nan')):.3f}")
        if best_run is None or m["val"]["pr_auc"] > best_run[3]["metrics"]["val"]["pr_auc"]:
            best_run = (model, vocab, thr, r)

    def agg(split, key):
        vals = [r["metrics"][split].get(key) for r in runs if r["metrics"][split].get(key) is not None]
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)} if vals else None

    summary = {s: {k: agg(s, k) for k in ("precision", "recall", "f1", "pr_auc",
                                          "false_positive_rate", "precision_at_50")}
               for s in EVAL_SETS}
    save_result(name, {"model": name, "config": vars(args), "summary": summary, "runs": runs})
    model, vocab, thr, r = best_run
    RESULTS_DIR.joinpath("models").mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "itos": vocab.itos, "threshold": thr,
                "normalize": args.normalize}, RESULTS_DIR / "models" / f"{name}.pt")
    print(f"{name} mean test F1 {summary['test']['f1']['mean']:.3f} ± {summary['test']['f1']['std']:.3f}")


if __name__ == "__main__":
    main()
