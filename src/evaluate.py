"""Metrics at passage and whole-novel level, and the country-group breakdowns."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .data import author_country


def macro_f1(y_true, y_pred) -> float:
    """Macro-F1 over the classes that occur in y_true. An author without a novel in the test fold has
    no F1 there; wrong predictions of that author still lower the recall of the true ones."""
    return f1_score(y_true, y_pred, labels=np.unique(y_true), average="macro", zero_division=0)


def macro_f1_scorer(estimator, X, y) -> float:
    return macro_f1(y, estimator.predict(X))


def scores(y_true, y_pred) -> dict:
    return {"macro_f1": macro_f1(y_true, y_pred),
            "accuracy": accuracy_score(y_true, y_pred)}


def per_class_f1(y_true, y_pred) -> pd.Series:
    labels = np.unique(np.concatenate([np.asarray(y_true), np.asarray(y_pred)]))
    return pd.Series(f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0), index=labels)


def novel_votes(novel_ids, y_true, y_pred) -> pd.DataFrame:
    """Whole-novel prediction: the author predicted for most of the novel's passages."""
    df = pd.DataFrame({"novel_id": novel_ids, "y_true": y_true, "y_pred": y_pred})
    return (df.groupby("novel_id")
              .agg(y_true=("y_true", "first"), y_pred=("y_pred", lambda s: s.value_counts().index[0]),
                   vote_share=("y_pred", lambda s: s.value_counts(normalize=True).iloc[0]))
              .reset_index())


def country_breakdown(y_true, y_pred, country_of: dict[str, str]) -> dict:
    """Author accuracy within each country group, and how many errors cross a country border."""
    t = pd.Series(np.asarray(y_true)).map(country_of)
    p = pd.Series(np.asarray(y_pred)).map(country_of)
    correct = np.asarray(y_true) == np.asarray(y_pred)
    out = {f"accuracy_{g}": correct[(t == g).to_numpy()].mean() for g in sorted(t.unique())}
    errors = ~correct
    out["cross_country_error_share"] = (t[errors] != p[errors]).mean() if errors.any() else 0.0
    return out


def confusion(y_true, y_pred, labels) -> pd.DataFrame:
    return pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels), index=labels, columns=labels)


def result_row(df, test_idx, y_true, y_pred) -> dict:
    """Passage, whole-novel and country-group metrics of one author-attribution run."""
    votes = novel_votes(df["novel_id"].iloc[test_idx].to_numpy(), y_true, y_pred)
    return {**{f"passage_{k}": v for k, v in scores(y_true, y_pred).items()},
            **{f"novel_{k}": v for k, v in scores(votes["y_true"], votes["y_pred"]).items()},
            **country_breakdown(y_true, y_pred, author_country(df))}


def save_run(row: dict, chunk_ids, y_true, y_pred, results: Path):
    """Append the metrics row, write the passage predictions and print one line."""
    append_results([row], results / "metrics.csv")
    name = f"{row['split']}_{row['model']}_{row['text']}_fold{row['test_fold']}_seed{row['seed']}.csv"
    (results / "predictions").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"chunk_id": np.asarray(chunk_ids), "y_true": y_true, "y_pred": y_pred}).to_csv(
        results / "predictions" / name, index=False, encoding="utf-8")
    novel = f"  novel acc {row['novel_accuracy']:.2f}" if "novel_accuracy" in row else ""
    print(f"{row['model']:15s} {row['text']:16s} fold {row['test_fold']}  macro-F1 {row['passage_macro_f1']:.3f}  "
          f"acc {row['passage_accuracy']:.3f}{novel}  ({row['seconds']}s)  {row['best_params']}", flush=True)


def append_results(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False, encoding="utf-8")
