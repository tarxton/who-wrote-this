"""BERTić (classla/bcms-bertic) on the same folds as the classic models.

    python -m src.run_bertic --mode frozen                    # embeddings + logistic regression
    python -m src.run_bertic --mode finetune                  # full fine-tuning, all three folds
    python -m src.run_bertic --mode finetune --folds 0 --texts text_masked

Passages longer than 512 tokens are read in overlapping windows and the window outputs are averaged,
so no author loses text to truncation. Fine-tuning uses fixed settings (no tuning on any fold).
Needs a GPU; fine-tuning fits in 4 GB. Results go to the same files as run_classic.
"""
import argparse
import json
import random
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from transformers import (AutoModel, AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from .data import RESULTS, ROOT, load_chunks, select_authors
from .evaluate import macro_f1_scorer, result_row, save_run
from .splits import inner_splits, outer_splits, passage_folds

MODEL = "classla/bcms-bertic"
MAX_LEN, STRIDE = 512, 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def windows(texts, tokenizer):
    """Token windows of all texts and, for each window, the position of its text."""
    enc = tokenizer(list(texts), truncation=True, max_length=MAX_LEN, stride=STRIDE,
                    return_overflowing_tokens=True)
    return enc["input_ids"], np.array(enc["overflow_to_sample_mapping"])


def batches(ids, order, size, tokenizer):
    for i in range(0, len(order), size):
        idx = order[i:i + size]
        batch = tokenizer.pad({"input_ids": [ids[j] for j in idx]}, return_tensors="pt")
        yield idx, {k: v.to(DEVICE) for k, v in batch.items()}


def average_windows(values, owner, n):
    out = np.zeros((n, values.shape[1]), dtype=np.float64)
    np.add.at(out, owner, values)
    return out / np.bincount(owner, minlength=n)[:, None]


def by_length(ids):
    return np.argsort([len(x) for x in ids])


@torch.inference_mode()
def embed(texts, batch_size=16) -> np.ndarray:
    """Mean of BERTić's last-layer token vectors, averaged over windows."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(DEVICE).eval()
    ids, owner = windows(texts, tokenizer)
    out = np.zeros((len(ids), model.config.hidden_size), dtype=np.float32)
    for idx, batch in batches(ids, by_length(ids), batch_size, tokenizer):
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
            hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"][..., None]
        out[idx] = ((hidden.float() * mask).sum(1) / mask.sum(1)).cpu().numpy()
    return average_windows(out, owner, len(texts))


def run_frozen(X, y, folds, train_idx, seed):
    pipe = Pipeline([("scale", StandardScaler()),
                     ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed))])
    search = GridSearchCV(pipe, {"clf__C": [0.001, 0.01, 0.1, 1.0, 10.0]}, cv=inner_splits(folds[train_idx]),
                          scoring=macro_f1_scorer, n_jobs=4)
    search.fit(X[train_idx], y[train_idx])
    return search.best_estimator_, search.best_params_, search.best_score_


def finetune(texts, y, seed, epochs, lr, batch_size, accumulate):
    """Train on all given passages; returns (model, tokenizer, classes)."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    classes, target = np.unique(y, return_inverse=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=len(classes)).to(DEVICE)
    ids, owner = windows(texts, tokenizer)
    label = torch.tensor(target[owner])
    weight = torch.tensor(len(y) / (len(classes) * np.bincount(target)), dtype=torch.float32, device=DEVICE)
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=lr)
    steps = epochs * -(-len(ids) // (batch_size * accumulate))
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    rng = np.random.default_rng(seed)
    model.train()
    for epoch in range(epochs):
        start, total = time.time(), 0.0
        n_batches = -(-len(ids) // batch_size)
        for b, (idx, batch) in enumerate(batches(ids, rng.permutation(len(ids)), batch_size, tokenizer), 1):
            with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
                logits = model(**batch).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), label[idx].to(DEVICE), weight=weight)
            scaler.scale(loss / accumulate).backward()
            total += loss.item()
            if b % accumulate == 0 or b == n_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer); scaler.update(); schedule.step(); optimizer.zero_grad()
            if b % 200 == 0:
                print(f"    epoch {epoch + 1} batch {b}/{n_batches} loss {total / b:.3f} "
                      f"({time.time() - start:.0f}s)", flush=True)
    return model.eval(), tokenizer, classes


@torch.inference_mode()
def predict(model, tokenizer, classes, texts, batch_size=16):
    ids, owner = windows(texts, tokenizer)
    out = np.zeros((len(ids), len(classes)), dtype=np.float32)
    for idx, batch in batches(ids, by_length(ids), batch_size, tokenizer):
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
            out[idx] = model(**batch).logits.float().softmax(-1).cpu().numpy()
    return classes[average_windows(out, owner, len(texts)).argmax(1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["frozen", "finetune"], required=True)
    ap.add_argument("--texts", nargs="+", default=["text"])
    ap.add_argument("--folds", nargs="+", type=int, default=None, help="outer test folds (default: all)")
    ap.add_argument("--min-novels", type=int, default=2, help="leave out authors with fewer novels")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--accumulate", type=int, default=4, help="batches per optimizer step")
    ap.add_argument("--save", action="store_true", help="keep the fine-tuned models in models/")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    df = select_authors(load_chunks(), args.min_novels)
    folds = passage_folds(df, "novel", min_folds=args.min_novels)
    y = df["author"].to_numpy()
    for text_col in args.texts:
        if text_col not in df:
            raise SystemExit(f"column {text_col!r} not in the passage table (run src.mask_names first?)")
        texts = df[text_col].to_numpy()
        X = embed(texts) if args.mode == "frozen" else None
        for k, train_idx, test_idx in outer_splits(folds, args.folds):
            start = time.time()
            if args.mode == "frozen":
                model, best, inner = run_frozen(X, y, folds, train_idx, args.seed)
                y_pred = model.predict(X[test_idx])
            else:
                best = {"epochs": args.epochs, "lr": args.lr, "batch": args.batch_size * args.accumulate}
                inner = float("nan")
                model, tokenizer, classes = finetune(texts[train_idx], y[train_idx], args.seed, args.epochs,
                                                     args.lr, args.batch_size, args.accumulate)
                y_pred = predict(model, tokenizer, classes, texts[test_idx])
                if args.save:
                    out = ROOT / "models" / f"bertic_{text_col}_fold{k}_seed{args.seed}"
                    model.config.id2label = dict(enumerate(classes.tolist()))
                    model.config.label2id = {c: i for i, c in enumerate(classes.tolist())}
                    model.save_pretrained(out); tokenizer.save_pretrained(out)
                del model
                torch.cuda.empty_cache()
            row = {"model": f"bertic_{args.mode}", "target": "author", "text": text_col, "test_fold": k,
                   "seed": args.seed, "n_train": len(train_idx), "n_test": len(test_idx), "inner_macro_f1": inner,
                   "best_params": json.dumps(best), "seconds": round(time.time() - start, 1),
                   "split": "novel", "tag": args.tag}
            row.update(result_row(df, test_idx, y[test_idx], y_pred))
            save_run(row, df["chunk_id"].iloc[test_idx], y[test_idx], y_pred, RESULTS)


if __name__ == "__main__":
    main()
