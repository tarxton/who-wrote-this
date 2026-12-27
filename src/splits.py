"""Leakage-safe splits.

Every passage gets a fold number (0, 1, 2). Two modes:

- "novel": the fold of the passage's novel, from splits.csv. Train and test never share a novel.
  This is the real evaluation and needs every author to have a novel in every fold.
- "block": each novel is cut into three contiguous blocks (beginning, middle, end) and the block is
  the fold. Train and test share novels, so scores are optimistic; use it only to test the pipeline
  while most authors have a single novel.

Outer loop: each fold in turn is the test set. Inner loop (tuning): the remaining folds, each held
out once. With three folds this gives two inner folds, and every author is in the training and the
validation part of each.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .data import SPLITS


def passage_folds(df: pd.DataFrame, mode: str = "novel", splits_path: Path | str = SPLITS,
                  n_folds: int = 3, min_folds: int = 3) -> np.ndarray:
    if mode == "novel":
        fold_of = pd.read_csv(splits_path, dtype={"novel_id": str}).set_index("novel_id")["fold"]
        missing = set(df["novel_id"]) - set(fold_of.index)
        if missing:
            raise ValueError(f"novels not in {splits_path}: {sorted(missing)}; re-run src.make_splits")
        folds = df["novel_id"].map(fold_of).to_numpy()
        present = pd.DataFrame({"author": df["author"], "fold": folds}).groupby("author")["fold"].nunique()
        short = present[present < min_folds]
        if len(short):
            raise ValueError(f"{len(short)} author(s) lack a novel in some fold ({', '.join(short.index)}); "
                             "add their novels or use mode='block' for a pipeline test")
        return folds
    if mode == "block":
        rank = df.groupby("novel_id")["chunk_index"].rank(method="first") - 1
        size = df.groupby("novel_id")["chunk_index"].transform("size")
        return np.floor(rank * n_folds / size).astype(int).to_numpy()
    raise ValueError(f"unknown mode: {mode}")


def outer_splits(folds: np.ndarray, test_folds=None):
    """Yield (test_fold, train_idx, test_idx)."""
    for k in sorted(set(folds)) if test_folds is None else test_folds:
        yield k, np.flatnonzero(folds != k), np.flatnonzero(folds == k)


def inner_splits(train_folds: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """CV splits for tuning inside one outer training set, as positions into that set
    (the format GridSearchCV's `cv` argument takes)."""
    return [(np.flatnonzero(train_folds != k), np.flatnonzero(train_folds == k))
            for k in sorted(set(train_folds))]
