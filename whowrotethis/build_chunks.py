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
    letter_repair  substitutions a faulty PDF text layer made, as "damaged>original"
                 (e.g. "c>č c>ć z>ž dj>đ"); undone word by word, see repair_letters
"""
import argparse
import itertools
import json
import math
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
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
# letters that some PDF fonts map to a neighbouring code page
CYR2LAT.update({"ñ": "đ", "Ñ": "Đ", "ð": "đ", "Ð": "Đ", "ĉ": "č", "Ĉ": "Č"})

DOWNLOAD_NOTICE = re.compile(r"This file was downloaded from Z-Library.*", re.S)


# ---------------------------------------------------------------- extraction
def read_pages(path: Path) -> list[str]:
    if path.suffix.lower() == ".txt":
        return [path.read_text(encoding="utf-8", errors="replace")]
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        # layout mode keeps glyphs of one word together better than the default mode
        # (the default splits words around č/ć/đ in some PDFs)
        pages = []
        for p in PdfReader(str(path)).pages:
            try:
                t = p.extract_text(extraction_mode="layout") or ""
            except Exception:
                t = ""
            # layout mode returns nothing, without an error, for some PDFs (e.g. OCR text layers)
            pages.append(t if t.strip() else (p.extract_text() or ""))
        return pages
    raise ValueError(f"unsupported file type: {path.suffix}")


def read_pages_cached(path: Path, cache_dir: Path) -> list[str]:
    """read_pages, stored on disk until the file changes (PDF extraction is the slow step)."""
    stat = path.stat()
    cached = cache_dir / f"{path.name}.{stat.st_size}.{stat.st_mtime_ns}.json"
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    pages = read_pages(path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # a lone surrogate from a broken font cannot be written as UTF-8
    pages = [p.encode("utf-8", "replace").decode("utf-8") for p in pages]
    cached.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    return pages


FOOTNOTE_LINE = re.compile(r"^\s*(\d{1,2})\s+\S")
# editors' translation notes, e.g. "Was will diese Person ... (njem.) - Što želi ova osoba ..."
TRANSLATION_NOTE = re.compile(r"\((?:njem|lat|franc|fr|tal|engl|mađ|grč|rus|češ|polj|tur|hebr|arap|perz)\.\)")


def strip_footnotes(pages: list[str]) -> list[str]:
    """Drop footnotes: from the first line that starts with a number which is either used as a
    marker earlier on the same page (e.g. 'Lächerlich!2' ... '2 Was will diese Person ...') or
    opens a translation note '(njem.)', to the end of the page; then remove the markers."""
    out = []
    for p in pages:
        lines = p.splitlines()
        cut = None
        for i, line in enumerate(lines):
            m = FOOTNOTE_LINE.match(line)
            if m and i > 0:
                body = "\n".join(lines[:i])
                if (re.search(rf"(?<=[^\s\d]){m.group(1)}(?!\d)", body)
                        or TRANSLATION_NOTE.search("\n".join(lines[i:i + 3]))):
                    cut = i
                    break
        if cut is None:
            out.append(p)
            continue
        body = "\n".join(lines[:cut])
        for num in {FOOTNOTE_LINE.match(l).group(1) for l in lines[cut:] if FOOTNOTE_LINE.match(l)}:
            body = re.sub(rf"(?<=[^\s\d-]){num}(?=[\s\"'»«.,;:!?)]|$)", "", body)
        out.append(body)
    return out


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
        # also drops lines holding only a page or chapter number ("12", "- 12 -", "3.", "IV.")
        # or a section break ("***")
        lines = [l for l in p.splitlines()
                 if key(l) not in repeated
                 and not re.fullmatch(r"\s*[-–—]?\s*(\d{1,4}|[IVXLC]{1,7})\.?\s*[-–—]?\s*", l)
                 and not re.fullmatch(r"\s*[*•·#~]+(\s*[*•·#~]+)*\s*", l)]
        out.append("\n".join(lines))
    return out


def clean(text: str) -> str:
    text = "".join(CYR2LAT.get(ch, ch) for ch in text)            # Cyrillic -> Latin
    text = text.replace("­", "")                              # soft hyphens
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)             # words hyphenated across lines
    text = re.sub(r"[„“”«»]", '"', text)
    text = re.sub(r"[‘’‚]", "'", text)
    text = re.sub(r"\.{4,}", "...", text)                          # dot leaders in lists and bills
    text = re.sub(r"\s+", " ", text)
    text = fix_ocr_digits(text)
    text = DOWNLOAD_NOTICE.sub("", text)
    return unify_dashes(text).strip()


def unify_dashes(text: str) -> str:
    """Which dash opens a line of dialogue (-, – or —) is the publisher's choice, not the author's.
    Every dash becomes a spaced '–'; hyphens inside words ('crno-bijeli') are kept."""
    text = re.sub(r"\s*[–—]+\s*|(?<!\w)-+\s*|\s*-+(?!\w)", " – ", text)
    return re.sub(r"(?: – ){2,}| {2,}", lambda m: " – " if "–" in m.group(0) else " ", text)


def fix_ocr_digits(text: str) -> str:
    """OCR misreads of the one-letter words 'I' and 'O' as '1' and '0'
    ('-1 znaš' -> '- I znaš', '0, čovječe!' -> 'O, čovječe!'). Numbers inside figures are kept."""
    text = re.sub(r"(?<!\S)([-–—])1(?=[\s,?!.]|$)", r"\1 I", text)                # dialogue '-1'
    text = re.sub(r"(?<![\w.,:/-])0(?=[\s,?!;\"']|$)(?!,\d)", "O", text)            # lone '0'
    text = re.sub(r"(?<=[.!?\"] )1(?= [a-zčćžšđ])", "I", text)                     # '. 1 tada'
    return text


SHORT_WORDS = {"i", "a", "u", "o", "je", "se", "na", "da", "li", "ni", "pa", "te", "ti", "mi",
               "ga", "mu", "ih", "im", "k", "s", "v", "z", "ne", "po", "za", "od", "do", "iz"}


def split_word_rate(text: str) -> float:
    words = re.findall(r"\w+", text.lower())
    vocab = Counter(words)
    frags = sum(1 for a, b in zip(words, words[1:]) if vocab[a + b] >= 3 and vocab[a] <= 3)
    return frags / max(len(words), 1)


def rejoin_split_words(text: str, reference: set[str]) -> tuple[str, int]:
    """Rejoin words a PDF text layer split in two ('osje ćajući' -> 'osjećajući', 'gospođ i' ->
    'gospođi'). `reference` holds words seen in the other, cleanly extracted novels.
    - a lone 'č', 'ć' or 'đ' is joined to the next word;
    - at a č/ć/đ boundary, a pair is joined when the joined form is a known word and at least
      one half is not ('već i' stays, 'gospođ i' is joined);
    - otherwise a pair is joined when the joined form occurs in the same novel and one half
      is rare there and is not a common short word."""
    vocab = Counter(re.findall(r"\w+", text.lower()))
    known = reference | {w for w, c in vocab.items() if c >= 2}
    joins = 0

    def lone(m):  # a lone 'č'/'ć'/'đ' belongs to the previous word ('sveščić') or the next ('č uvala')
        nonlocal joins
        prev, letter, nxt = m.group(1), m.group(2), m.group(3)
        joins += 1
        if (prev + letter).lower() in known:
            return prev + letter + " " + nxt
        return prev + " " + letter + nxt if nxt[:1].islower() else m.group(0)

    text = re.sub(r"(\w+) ([čćđČĆĐ]) (\w+)", lone, text)
    vocab = Counter(re.findall(r"\w+", text.lower()))
    known = reference | {w for w, c in vocab.items() if c >= 2}

    def should_join(a: str, b: str) -> bool:
        la, lb = a.lower(), b.lower()
        if (la[-1] in "čćđ" or lb[0] in "čćđ") and b[:1].islower():
            a_word, b_word = la in reference, lb in reference
            if la + lb in known and not (a_word and b_word):          # 'gospođ i', 'no ći'
                return True
            if (a[:1].islower() and la[-1] in "čćđ" and not a_word
                    and (len(lb) <= 3 or lb[0] in "aeiou")):           # 'simetrič ne', 'zaključ anom'
                return True
            # 'nau čnik': neither half is a word and one is a short fragment
            return not (a_word or b_word) and min(len(la), len(lb)) <= 3
        if vocab[la + lb] < 2 or (vocab[la] > 2 and vocab[lb] > 2):
            return False
        return not ((lb in SHORT_WORDS and vocab[la] >= 2) or (la in SHORT_WORDS and vocab[lb] >= 2))

    last_join_end = -1

    def repl(m):
        nonlocal joins, last_join_end
        if m.start() == last_join_end:  # this word was just glued to the previous one: no chains
            return m.group(0)
        if should_join(m.group(1), m.group(2)):
            joins += 1
            last_join_end = m.end()
            return m.group(1)          # drop the space
        return m.group(0)

    # the second word is only looked ahead at, so every adjacent pair gets checked
    return re.sub(r"(?<!\w)(\w+) (?=(\w+)(?!\w))", repl, text), joins


def _grams(word: str) -> list[str]:
    w = f"^{word}$"
    return [w[i:i + 4] for i in range(max(len(w) - 3, 1))]


def repair_letters(text: str, rules: str, reference: Counter) -> tuple[str, int]:
    """Undo letter substitutions made by a faulty text layer ('kuca' -> 'kuća', 'mogude' -> 'moguće').
    `rules` lists them as "damaged>original"; `reference` counts the words of the undamaged novels.
    Each word gets the most frequent reference word it can stand for. Words the reference does not
    know get the variant whose letter 4-grams are most common in the reference vocabulary."""
    options: dict[str, list[str]] = {}
    for rule in rules.split():
        bad, good = rule.split(">")
        options.setdefault(bad, [bad]).append(good)
    splitter = re.compile("(" + "|".join(sorted(map(re.escape, options), key=len, reverse=True)) + ")")
    grams = Counter(g for w in reference for g in _grams(w))
    memo: dict[str, str] = {}

    def best(word: str) -> str:
        if word not in memo:
            parts = [options.get(p, [p]) for p in splitter.split(word)]
            if math.prod(map(len, parts)) > 5000:
                return word
            variants = ["".join(v) for v in itertools.product(*parts)]
            memo[word] = max(variants, key=lambda v: (reference[v], sum(math.log1p(grams[g]) for g in _grams(v))
                                                      / len(_grams(v))))
        return memo[word]

    changed = 0

    def repl(m):
        nonlocal changed
        w = m.group(0)
        out = best(w.lower())
        if out == w.lower():
            return w
        changed += 1
        if w.isupper() and len(w) > 1:
            return out.upper()
        return out[:1].upper() + out[1:] if w[:1].isupper() else out

    return re.sub(r"[^\W\d_]+", repl, text), changed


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
    ap.add_argument("--cache", default=".cache", help="folder for the extracted PDF pages")
    ap.add_argument("--jobs", type=int, default=4, help="PDFs read in parallel")
    args = ap.parse_args()

    meta = pd.read_csv(args.meta, dtype=str).fillna("")
    texts_dir = Path(args.texts)
    novels, texts = {}, {}

    present = [m for _, m in meta.iterrows() if (texts_dir / m["file_name"]).exists()]
    missing = [n for n in meta["novel_id"] if n not in {m["novel_id"] for m in present}]
    paths = [texts_dir / m["file_name"] for m in present]
    with ProcessPoolExecutor(args.jobs) as pool:
        all_pages = list(pool.map(read_pages_cached, paths, itertools.repeat(Path(args.cache))))

    for m, pages in zip(present, all_pages):
        raw_chars = sum(len(p.strip()) for p in pages)
        if raw_chars < 1000:
            print(f"  ! {m['novel_id']}: almost no text extracted ({raw_chars} chars). "
                  "The PDF is probably a scan; run OCR on it first (see README).", file=sys.stderr)
            continue
        text = trim(clean("\n".join(strip_running_lines(strip_footnotes(pages)))),
                    m["start_after"], m["end_before"], m["novel_id"])
        texts[m["novel_id"]] = (m, text, split_word_rate(text))

    # PDFs whose text layer splits words: rejoin, using the cleanly extracted novels as a word list
    split_limit = 0.0008  # cleanly extracted novels stay around 0.02%
    counts = Counter()
    for m, text, rate in texts.values():
        if rate <= split_limit and not m.get("letter_repair"):
            counts.update(re.findall(r"[^\W\d_]+", text.lower()))
    reference = set(counts)
    for nid, (m, text, rate) in texts.items():
        if m.get("letter_repair"):
            text, changed = repair_letters(text, m["letter_repair"], counts)
            print(f"  i {nid}: repaired damaged letters ({m['letter_repair']}) in {changed} words", file=sys.stderr)
            texts[nid] = (m, text, rate)
    for nid, (m, text, rate) in texts.items():
        if rate > split_limit:
            text, joins = rejoin_split_words(text, reference)
            print(f"  i {nid}: PDF text layer splits words ({rate:.2%} suspect pairs); rejoined {joins}, "
                  f"now {split_word_rate(text):.2%}. A better edition would fix the rest.", file=sys.stderr)
            texts[nid] = (m, text, rate)

    for nid, (m, text, _) in texts.items():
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
