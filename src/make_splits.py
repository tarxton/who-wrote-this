"""Assign every novel in metadata.csv to one of three folds, so that each author has a novel in
every fold. Run once and commit the result; all models read the same file.

    python -m src.make_splits

Outer evaluation rotates the test fold (0, 1, 2); inside each outer fold the two remaining folds
are the cross-validation folds for tuning. Fold 0 is the primary test fold, used for the most
expensive runs (BERTić fine-tuning) when not every outer fold can be run.

The assignment is random but fixed by the seed. Re-running with the same metadata gives the same
file; adding a novel to an author only moves that author's novels.
"""
import argparse
import random
from pathlib import Path

import pandas as pd

N_FOLDS = 3
ROOT = Path(__file__).resolve().parent.parent


def assign_folds(meta: pd.DataFrame, seed: int = 42, n_folds: int = N_FOLDS) -> pd.DataFrame:
    rows = []
    for author, group in meta.groupby("author", sort=True):
        novels = sorted(group["novel_id"])
        random.Random(f"{seed}-{author}").shuffle(novels)
        rows += [{"novel_id": n, "author": author, "fold": i % n_folds} for i, n in enumerate(novels)]
    return pd.DataFrame(rows).sort_values("novel_id").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", default=ROOT / "whowrotethis" / "metadata.csv")
    ap.add_argument("--out", default=ROOT / "whowrotethis" / "splits.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    meta = pd.read_csv(args.meta, dtype=str)
    splits = assign_folds(meta, args.seed)
    few = splits.groupby("author")["novel_id"].count()
    for author in few[few < N_FOLDS].index:
        print(f"  ! {author}: fewer than {N_FOLDS} novels, some folds have no novel by this author")
    splits.to_csv(args.out, index=False, encoding="utf-8")
    print(f"Wrote {args.out}: {len(splits)} novels")
    print(splits.pivot(index="author", columns="fold", values="novel_id").to_string())


if __name__ == "__main__":
    main()
