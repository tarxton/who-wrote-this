import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "whowrotethis"))
from build_chunks import repair_letters, unify_dashes
from src.data import select_authors
from src.evaluate import macro_f1
from src.features import FunctionWords, StyleFeatures
from src.make_splits import assign_folds
from src.mask_names import mask_tokens
from src.models import BurrowsDelta
from src.splits import inner_splits, outer_splits, passage_folds


def toy_passages():
    rows = []
    for a in "ABC":
        for n in range(3):
            for i in range(6):
                rows.append({"author": a, "novel_id": f"{a}_N{n}", "chunk_index": i, "chunk_id": f"{a}_N{n}_{i}"})
    return pd.DataFrame(rows)


def test_assign_folds_gives_each_author_one_novel_per_fold():
    meta = toy_passages().drop_duplicates("novel_id")[["novel_id", "author"]]
    splits = assign_folds(meta)
    assert (splits.groupby("author")["fold"].nunique() == 3).all()
    assert assign_folds(meta).equals(splits)  # deterministic


def test_novel_split_never_shares_a_novel(tmp_path):
    df = toy_passages()
    path = tmp_path / "splits.csv"
    assign_folds(df.drop_duplicates("novel_id")[["novel_id", "author"]]).to_csv(path, index=False)
    folds = passage_folds(df, "novel", path)
    for _, train, test in outer_splits(folds):
        assert not set(df.novel_id.iloc[train]) & set(df.novel_id.iloc[test])
        assert set(df.author.iloc[test]) == {"A", "B", "C"}
        for inner_train, inner_val in inner_splits(folds[train]):
            ids = df.novel_id.iloc[train].to_numpy()
            assert not set(ids[inner_train]) & set(ids[inner_val])


def test_novel_split_refuses_authors_missing_a_fold(tmp_path):
    df = toy_passages()
    path = tmp_path / "splits.csv"
    assign_folds(df.drop_duplicates("novel_id")[["novel_id", "author"]]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="lack a novel"):
        passage_folds(df[df.novel_id != "A_N0"], "novel", path)


def test_block_split_uses_contiguous_thirds():
    df = toy_passages()
    folds = passage_folds(df, "block")
    one = folds[(df.novel_id == "A_N0").to_numpy()]
    assert list(one) == [0, 0, 1, 1, 2, 2]


def test_function_words_learn_vocabulary_from_training_texts_only():
    fw = FunctionWords(n=2).fit(["i da i da pa", "i da"])
    assert set(fw.get_feature_names_out()) == {"i", "da"}
    X = fw.transform(["i i novo novo"])
    assert X.shape == (1, 2) and X.sum() == pytest.approx(0.5)


def test_style_features_shape_matches_names():
    sf = StyleFeatures()
    X = sf.fit_transform(["Prva rečenica, kratka. Druga je duža od prve!", "Jedna."])
    assert X.shape == (2, len(sf.get_feature_names_out()))
    assert np.isfinite(X).all()


def test_burrows_delta_picks_nearest_author():
    rng = np.random.default_rng(0)
    a = rng.normal(0.0, 0.1, (20, 5))
    b = rng.normal(1.0, 0.1, (20, 5))
    clf = BurrowsDelta().fit(np.vstack([a, b]), ["A"] * 20 + ["B"] * 20)
    assert list(clf.predict([[0, 0, 0, 0, 0], [1, 1, 1, 1, 1]])) == ["A", "B"]


def test_select_authors_drops_only_authors_with_too_few_novels(tmp_path):
    df = toy_passages()
    df = df[~df.novel_id.isin(["A_N0", "A_N1", "B_N0"])]
    kept = select_authors(df, 2)
    assert set(kept.author) == {"B", "C"}
    path = tmp_path / "splits.csv"
    assign_folds(toy_passages().drop_duplicates("novel_id")[["novel_id", "author"]]).to_csv(path, index=False)
    assert set(passage_folds(kept, "novel", path, min_folds=2)) == {0, 1, 2}


def test_macro_f1_ignores_authors_absent_from_the_test_fold():
    assert macro_f1(["A", "A", "B", "B"], ["A", "A", "B", "C"]) == pytest.approx((1 + 2 / 3) / 2)


def test_mask_tokens_replaces_each_entity_once():
    tokens = [("Došao", "O"), ("je", "O"), ("Filip", "B-PER"), ("Latinovicz", "I-PER"), ("u", "O"),
              ("Zagreb", "B-LOC"), (".", "O")]
    assert mask_tokens("Došao je Filip Latinovicz u Zagreb.", tokens) == "Došao je NN u NN."


def test_unify_dashes_keeps_hyphenated_words():
    assert unify_dashes('-Idem — reče - u crno-bijelo') == ' – Idem – reče – u crno-bijelo'


def test_repair_letters_prefers_known_words():
    reference = Counter({"kuća": 9, "vodi": 5, "moguće": 4, "vođa": 1})
    assert repair_letters("Kuda vodi mogude", "d>ć", reference)[0] == "Kuća vodi moguće"
