"""Replace names of people, places and organisations with a placeholder, so that a model cannot
recognise an author by recurring characters or settings.

    python -m src.mask_names

Names are found with classla's named-entity recogniser: the Croatian model for ijekavian novels, the
Serbian one for ekavian. Writes whowrotethis/text_masked.csv, which load_chunks joins to the passage
table as the column `text_masked`. Re-run it after every build_chunks.py.
"""
import argparse

import pandas as pd

from .data import CHUNKS, MASKED, text_hash

PLACEHOLDER = "NN"
LANGUAGE = {"ijekavian": "hr", "ekavian": "sr"}


def mask_tokens(text: str, tokens: list[tuple[str, str]]) -> str:
    """Replace every entity in `text` with one placeholder. `tokens` are the (token, BIO tag) pairs
    of the text in order; they are located by searching, as classla's entity offsets are unreliable."""
    out, pos, in_entity = [], 0, False
    for token, tag in tokens:
        start = text.find(token, pos)
        if start < 0:                       # token altered by the tokenizer: leave the text as it is
            in_entity = False
            continue
        if tag == "O":
            out.append(text[pos:start] + token)
        elif tag.startswith("B-") or not in_entity:
            out.append(text[pos:start] + PLACEHOLDER)
        # a following I- token is swallowed together with the space before it
        in_entity = tag != "O"
        pos = start + len(token)
    return "".join(out) + text[pos:]


def mask_passages(texts: list[str], nlp, batch: int = 20) -> list[str]:
    masked = []
    for i in range(0, len(texts), batch):
        part = texts[i:i + batch]
        # every passage is its own paragraph, so passages can be told apart in the output
        paragraphs, current = [], None
        for sentence in nlp("\n\n".join(part)).sentences:
            if "# newpar" in (sentence._metadata or "") or current is None:
                current = []
                paragraphs.append(current)
            current += [(t.text, t.ner) for t in sentence.tokens]
        if len(paragraphs) != len(part):
            raise RuntimeError(f"classla returned {len(paragraphs)} paragraphs for {len(part)} passages")
        masked += [mask_tokens(t, p) for t, p in zip(part, paragraphs)]
    return masked


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    import classla
    import torch

    df = pd.read_csv(CHUNKS, dtype=str)
    parts = []
    for variant, group in df.groupby("variant"):
        lang = LANGUAGE[variant]
        classla.download(lang, processors="tokenize,ner")
        nlp = classla.Pipeline(lang, processors="tokenize,ner", use_gpu=torch.cuda.is_available(), verbose=False)
        masked = mask_passages(group["text"].tolist(), nlp)
        parts.append(pd.DataFrame({"chunk_id": group["chunk_id"], "text_hash": group["text"].map(text_hash),
                                   "text_masked": masked}))
        print(f"{variant}: {len(group)} passages, {sum(t.split().count(PLACEHOLDER) for t in masked)} standalone names")
    out = pd.concat(parts).set_index("chunk_id").loc[df["chunk_id"]].reset_index()
    out.to_csv(MASKED, index=False, encoding="utf-8")
    print(f"Wrote {MASKED}")


if __name__ == "__main__":
    main()
