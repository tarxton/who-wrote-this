# Who Wrote This? – building the dataset

## Setup
```
pip install -r requirements.txt
```

## Steps
1. Put the novel files in a folder `texts/`, named as in the `file_name` column of `metadata.csv`
   (e.g. `BIH_ANDRIC_N1.pdf`). `.pdf` and `.txt` are supported.
2. Fill in `metadata.csv`: `edition`, `variant` (ekavian/ijekavian), missing years and titles.
   Optionally set `start_after` (first words of chapter one) and `end_before` (start of an
   afterword or table of contents) to cut front and back matter.
   If the PDF's text layer lost or swapped letters, list the substitutions in `letter_repair`
   as `damaged>original`, e.g. `c>č c>ć z>ž dj>đ` or `d>ć`.
3. Run:
   ```
   python build_chunks.py --texts texts --meta metadata.csv --out authorship_chunks.csv
   ```
   Options: `--words 300` (passage length), `--cap 400` (max passages per author, 0 = no cap).

The script prints passages per author and warns about missing files, scanned PDFs,
undetected variants and authors with fewer than 3 novels. It can be run on a partial collection.

## What the script does
- Extracts text from PDFs, removes page numbers, chapter numbers, section breaks, running headers/footers
  and footnotes, joins words hyphenated across lines.
- Fixes OCR misreads of `I`/`O` as `1`/`0`, and rejoins words split by a faulty PDF text layer
  (only for PDFs where this is detected; it prints a note when it happens).
- Transliterates Cyrillic to Latin, normalises quotes, and writes every dash as a spaced `–`
  (which dash opens dialogue is the publisher's choice, not the author's).
- Undoes the substitutions in `letter_repair` word by word, using the vocabulary of the undamaged
  novels. Tested by damaging clean novels the same way: 99.2% and 99.8% of words come out right.
- Cuts each novel into 300-word passages (the incomplete last passage is dropped).
- Caps passages per author, spread evenly across novels and through each novel.
- Adds `text_normalised`: the passage with ijekavian forms and Croatian/Serbian lexical doublets
  mapped to one form (`normalise.py`). The rules are approximate: check a sample by hand and extend
  `WORD_MAP` and the exception lists in `normalise.py`.
- If `variant` is empty, it guesses it from marker words and tells you to confirm it.

## Scanned PDFs
If a PDF has no text layer the script skips it. Run OCR first, e.g.
```
ocrmypdf -l hrv+srp+srp_latn+bos input.pdf output.pdf
```

## Output columns
chunk_id, author, country_group, variant, novel_id, title, year, edition, chunk_index, n_words, text, text_normalised
