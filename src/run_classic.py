"""Train and evaluate the classic models with nested, leakage-safe cross-validation.

    python -m src.run_classic                                 # all models, original text, all folds
    python -m src.run_classic --models delta svm --texts text text_normalised
    python -m src.run_classic --split block                   # pipeline test while authors have 1 novel

For each outer fold, hyperparameters are tuned by GridSearchCV on the inner folds (macro-F1), the
best setting is refitted on the whole outer training set and scored on the held-out fold.
Appends one row per run to results/metrics.csv and writes passage predictions to
results/predictions/.
"""
import argparse
import json
import time

import pandas as pd
from sklearn.model_selection import GridSearchCV

from .data import RESULTS, author_country, load_chunks
from .evaluate import append_results, country_breakdown, novel_votes, scores
from .models import MODELS
from .splits import inner_splits, outer_splits, passage_folds


def run_one(df, folds, model_name, text_col, test_fold, train_idx, test_idx, seed, n_jobs):
    target = "country_group" if model_name == "probe" else "author"
    pipe, grid = MODELS[model_name](seed)
    X_train, y_train = df[text_col].iloc[train_idx].tolist(), df[target].iloc[train_idx].to_numpy()
    X_test, y_test = df[text_col].iloc[test_idx].tolist(), df[target].iloc[test_idx].to_numpy()

    start = time.time()
    if grid:
        search = GridSearchCV(pipe, grid, cv=inner_splits(folds[train_idx]), scoring="f1_macro",
                              n_jobs=n_jobs, refit=True)
        search.fit(X_train, y_train)
        model, best, inner_f1 = search.best_estimator_, search.best_params_, search.best_score_
    else:
        model, best, inner_f1 = pipe.fit(X_train, y_train), {}, float("nan")
    y_pred = model.predict(X_test)
    seconds = time.time() - start

    row = {"model": model_name, "target": target, "text": text_col, "test_fold": test_fold, "seed": seed,
           "n_train": len(train_idx), "n_test": len(test_idx), "inner_macro_f1": inner_f1,
           **{f"passage_{k}": v for k, v in scores(y_test, y_pred).items()},
           "best_params": json.dumps(best, default=str), "seconds": round(seconds, 1)}
    if target == "author":
        votes = novel_votes(df["novel_id"].iloc[test_idx], y_test, y_pred)
        row.update({f"novel_{k}": v for k, v in scores(votes["y_true"], votes["y_pred"]).items()})
        row.update(country_breakdown(y_test, y_pred, author_country(df)))
    preds = pd.DataFrame({"chunk_id": df["chunk_id"].iloc[test_idx].to_numpy(), "y_true": y_test, "y_pred": y_pred})
    return row, preds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--texts", nargs="+", default=["text"])
    ap.add_argument("--split", choices=["novel", "block"], default="novel")
    ap.add_argument("--folds", nargs="+", type=int, default=None, help="outer test folds (default: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--tag", default="", help="free label stored with the results")
    args = ap.parse_args()

    df = load_chunks()
    folds = passage_folds(df, args.split)
    if args.split == "block":
        print("Block split: train and test share novels. Scores are optimistic; pipeline test only.\n")
    pred_dir = RESULTS / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    for text_col in args.texts:
        if text_col not in df:
            raise SystemExit(f"column {text_col!r} not in the passage table")
        for model_name in args.models:
            for k, train_idx, test_idx in outer_splits(folds, args.folds):
                row, preds = run_one(df, folds, model_name, text_col, k, train_idx, test_idx,
                                     args.seed, args.n_jobs)
                row.update({"split": args.split, "tag": args.tag})
                append_results([row], RESULTS / "metrics.csv")
                preds.to_csv(pred_dir / f"{args.split}_{model_name}_{text_col}_fold{k}_seed{args.seed}.csv",
                             index=False, encoding="utf-8")
                novel = f"  novel acc {row['novel_accuracy']:.2f}" if "novel_accuracy" in row else ""
                print(f"{model_name:9s} {text_col:16s} fold {k}  macro-F1 {row['passage_macro_f1']:.3f}  "
                      f"acc {row['passage_accuracy']:.3f}{novel}  ({row['seconds']}s)  {row['best_params']}")


if __name__ == "__main__":
    main()
