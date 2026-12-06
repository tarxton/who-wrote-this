"""Metrics at passage and whole-novel level, and the country-group breakdowns."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def scores(y_true, y_pred) -> dict:
    return {"macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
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


def append_results(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False, encoding="utf-8")
