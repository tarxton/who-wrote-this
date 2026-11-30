#!/usr/bin/env python3
"""Build authorship_chunks.csv from the novel files listed in metadata.csv.

Usage:
    python build_chunks.py --texts texts/ --meta metadata.csv --out authorship_chunks.csv

Each row of metadata.csv describes one novel. The file named in `file_name`
(.pdf or .txt) must be in the --texts folder. Missing files are skipped with a
warning, so the script can be run on a partial collection.

Optional per-novel columns in metadata.csv:
    start_after  text is kept only after the first occurrence of this phrase
                 (e.g. the first words of chapter one), to drop front matter
    end_before   text is cut at the last occurrence of this phrase
                 (e.g. the start of the afterword or table of contents)
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from normalise import normalise_variant, ijekavian_share

COLUMNS = ["chunk_id", "author", "country_group", "variant", "novel_id", "title", "year",
           "edition", "chunk_index", "n_words", "text", "text_normalised"]

CYR2LAT = {
    "А": "A", "Б": "B", "В": "V", "Г": "G", "Д": "D", "Ђ": "Đ", "Е": "E", "Ж": "Ž", "З": "Z", "И": "I",
    "Ј": "J", "К": "K", "Л": "L", "Љ": "Lj", "М": "M", "Н": "N", "Њ": "Nj", "О": "O", "П": "P", "Р": "R",
    "С": "S", "Т": "T", "Ћ": "Ć", "У": "U", "Ф": "F", "Х": "H", "Ц": "C", "Ч": "Č", "Џ": "Dž", "Ш": "Š",
}
CYR2LAT.update({k.lower(): v.lower() for k, v in CYR2LAT.items()})


# ---------------------------------------------------------------- extraction
def read_pages(path: Path) -> list[str]:
    if path.suffix.lower() == ".txt":
        return [path.read_text(encoding="utf-8", errors="replace")]
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return [(p.extract_text() or "") for p in PdfReader(str(path)).pages]
    raise ValueError(f"unsupported file type: {path.suffix}")


def strip_running_lines(pages: list[str]) -> list[str]:
    """Remove page numbers and running headers/footers (short lines repeated on many pages)."""
    if len(pages) < 5:
        return pages
    def key(line):  # ignore digits so "12 Title" and "13 Title" count as the same header
        return re.sub(r"\d+", "#", line.strip().lower())
    counts = Counter(k for p in pages for k in {key(l) for l in p.splitlines() if 0 < len(l.strip()) <= 60})
    repeated = {k for k, c in counts.items() if c >= 0.3 * len(pages)}
    out = []
    for p in pages:
        lines = [l for l in p.splitlines()
                 if key(l) not in repeated and not re.fullmatch(r"\s*[-–—]?\s*\d{1,4}\s*[-–—]?\s*", l)]
        out.append("\n".join(lines))
    return out


def clean(text: str) -> str:
    text = "".join(CYR2LAT.get(ch, ch) for ch in text)            # Cyrillic -> Latin
    text = text.replace("­", "")                              # soft hyphens
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)             # words hyphenated across lines
    text = re.sub(r"[„“”«»]", '"', text)
    text = re.sub(r"[‘’‚]", "'", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def trim(text: str, start_after, end_before, novel_id) -> str:
    if isinstance(start_after, str) and start_after.strip():
        i = text.find(start_after.strip())
        if i < 0:
            print(f"  ! {novel_id}: start_after phrase not found, keeping full text", file=sys.stderr)
        else:
            text = text[i:]
    if isinstance(end_before, str) and end_before.strip():
        j = text.rfind(end_before.strip())
        if j < 0:
            print(f"  ! {novel_id}: end_before phrase not found", file=sys.stderr)
        else:
            text = text[:j]
    return text


# ---------------------------------------------------------------- chunking
def is_word(token: str) -> bool:
    return any(c.isalpha() for c in token)


def chunk(text: str, n: int) -> list[str]:
    """Cut text into passages of exactly n words. Punctuation-only tokens (e.g. dialogue
    dashes) stay in the text but are not counted as words. The incomplete tail is dropped."""
    chunks, current, count = [], [], 0
    for tok in text.split():
        if is_word(tok) and count == n:      # passage full: start a new one at the next word
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(tok)
        count += is_word(tok)
    if count == n:
        chunks.append(" ".join(current))
    return chunks


def cap_author(novels: dict[str, list[int]], cap: int) -> dict[str, list[int]]:
    """Keep at most `cap` passages per author, spread evenly across novels and within each novel."""
    total = sum(len(v) for v in novels.values())
    if total <= cap:
        return novels
    quota = {k: 0 for k in novels}
    left = cap
    while left > 0:                       # round-robin so short novels are not starved
        progressed = False
        for k, idx in novels.items():
            if left and quota[k] < len(idx):
                quota[k] += 1; left -= 1; progressed = True
        if not progressed:
            break
    out = {}
    for k, idx in novels.items():
        q = quota[k]
        step = len(idx) / q if q else 0
        out[k] = [idx[int(i * step)] for i in range(q)]  # evenly spaced through the novel
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", default="texts", help="folder with the novel files")
    ap.add_argument("--meta", default="metadata.csv")
    ap.add_argument("--out", default="authorship_chunks.csv")
    ap.add_argument("--words", type=int, default=300, help="words per passage")
    ap.add_argument("--cap", type=int, default=400, help="max passages per author (0 = no cap)")
    args = ap.parse_args()

    meta = pd.read_csv(args.meta, dtype=str).fillna("")
    texts_dir = Path(args.texts)
    novels, missing = {}, []

    for _, m in meta.iterrows():
        path = texts_dir / m["file_name"]
        if not path.exists():
            missing.append(m["novel_id"]); continue
        pages = read_pages(path)
        raw_chars = sum(len(p.strip()) for p in pages)
        if raw_chars < 1000:
            print(f"  ! {m['novel_id']}: almost no text extracted ({raw_chars} chars). "
                  "The PDF is probably a scan; run OCR on it first (see README).", file=sys.stderr)
            continue
        text = trim(clean("\n".join(strip_running_lines(pages))), m["start_after"], m["end_before"], m["novel_id"])
        variant = m["variant"]
        if not variant:
            share = ijekavian_share(text)
            variant = "ijekavian" if share > 0.5 else "ekavian"
            print(f"  i {m['novel_id']}: variant not set, detected {variant} "
                  f"(ijekavian share {share:.0%}) - check and fill it in metadata.csv", file=sys.stderr)
        novels[m["novel_id"]] = (m, variant, chunk(text, args.words))

    if missing:
        print(f"  i {len(missing)} novel file(s) not found, skipped: {', '.join(missing)}", file=sys.stderr)
    if not novels:
        sys.exit("No novels processed - check --texts and the file_name column.")

    # cap per author
    by_author = {}
    for nid, (m, _, chunks) in novels.items():
        by_author.setdefault(m["author"], {})[nid] = list(range(len(chunks)))
    keep = {}
    for author, nov in by_author.items():
        keep.update(cap_author(nov, args.cap) if args.cap else nov)

    rows = []
    for nid, (m, variant, chunks) in novels.items():
        for i in keep[nid]:
            rows.append({
                "chunk_id": f"{nid}_{i:04d}", "author": m["author"], "country_group": m["country_group"],
                "variant": variant, "novel_id": nid, "title": m["title"], "year": m["year"],
                "edition": m["edition"], "chunk_index": i, "n_words": args.words,
                "text": chunks[i], "text_normalised": normalise_variant(chunks[i]),
            })
    df = pd.DataFrame(rows, columns=COLUMNS)
    df.to_csv(args.out, index=False, encoding="utf-8")

    # summary
    print(f"\nWrote {args.out}: {len(df)} rows x {len(df.columns)} columns")
    summary = df.groupby(["country_group", "author"]).agg(novels=("novel_id", "nunique"), passages=("chunk_id", "size"))
    print(summary.to_string())
    few = summary[summary["novels"] < 3]
    if len(few):
        print(f"\n  ! {len(few)} author(s) have fewer than 3 novels - needed for the planned split.", file=sys.stderr)


if __name__ == "__main__":
    main()
