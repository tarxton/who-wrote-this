"""Loading the passage table."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "whowrotethis" / "authorship_chunks.csv"
SPLITS = ROOT / "whowrotethis" / "splits.csv"
RESULTS = ROOT / "results"

# text versions a model can be trained on; text_masked is added by the name-masking step
TEXT_VERSIONS = ("text", "text_normalised", "text_masked")


def load_chunks(path: Path | str = CHUNKS) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"chunk_id": str, "novel_id": str, "author": str, "country_group": str})
    return df.reset_index(drop=True)


def author_country(df: pd.DataFrame) -> dict[str, str]:
    """Author -> country group, for analysis of confusions (never a model input)."""
    return df.drop_duplicates("author").set_index("author")["country_group"].to_dict()
