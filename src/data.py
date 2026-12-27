"""Loading the passage table."""
import zlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "whowrotethis" / "authorship_chunks.csv"
SPLITS = ROOT / "whowrotethis" / "splits.csv"
MASKED = ROOT / "whowrotethis" / "text_masked.csv"
RESULTS = ROOT / "results"

# text versions a model can be trained on; text_masked is added by the name-masking step
TEXT_VERSIONS = ("text", "text_normalised", "text_masked")


def load_chunks(path: Path | str = CHUNKS) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"chunk_id": str, "novel_id": str, "author": str, "country_group": str})
    if Path(path) == CHUNKS and MASKED.exists():
        masked = pd.read_csv(MASKED, dtype=str).set_index("chunk_id").reindex(df["chunk_id"])
        if (masked["text_hash"].to_numpy() == df["text"].map(text_hash).to_numpy()).all():
            df["text_masked"] = masked["text_masked"].to_numpy()
        else:
            print("text_masked.csv does not match the passages; re-run python -m src.mask_names")
    return df.reset_index(drop=True)


def text_hash(text: str) -> str:
    return f"{zlib.crc32(text.encode('utf-8')):08x}"


def select_authors(df: pd.DataFrame, min_novels: int) -> pd.DataFrame:
    """Keep authors with at least `min_novels` novels: with one novel an author can never be in both
    the training and the test set. An author with two is missing from the test set of one fold."""
    novels = df.groupby("author")["novel_id"].nunique()
    dropped = novels[novels < min_novels]
    if len(dropped):
        print(f"Left out, fewer than {min_novels} novels: {'; '.join(dropped.index)}")
    return df[~df["author"].isin(dropped.index)].reset_index(drop=True)


def author_country(df: pd.DataFrame) -> dict[str, str]:
    """Author -> country group, for analysis of confusions (never a model input)."""
    return df.drop_duplicates("author").set_index("author")["country_group"].to_dict()
