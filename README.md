# Who Wrote This?

Authorship attribution in Bosnian, Croatian and Serbian novels with classic stylometry and BERTić.

Given a 300-word passage of prose, predict which of 15 novelists wrote it (5 born in Bosnia and Herzegovina, 5 in Croatia, 5 in Serbia), and test whether models learn real style or shortcuts such as the language standard (ekavian vs ijekavian, Croatian vs Serbian vocabulary) or character names.

## Repository layout

```
whowrotethis/        data gathering: builds authorship_chunks.csv from the novel files
  build_chunks.py    PDF/TXT -> cleaned, Latin-script, 300-word passages
  normalise.py       variant normalisation (ijekavian -> ekavian, lexical doublets)
  metadata.csv       one row per novel (author, country group, title, year, edition, variant)
  authorship_chunks.csv  generated dataset, one row per passage
  splits.csv         fold (0-2) of every novel; shared by all models
  texts/             novel files (private repository only; do not redistribute)
src/                 shared code
  data.py            loading the passage table
  make_splits.py     writes splits.csv
  splits.py          novel-level outer and inner folds
  features.py        function words, character n-grams, style features
  models.py          majority, Burrows' Delta, logistic regression, SVM, random forest, probe
  evaluate.py        macro-F1, novel-level votes, country-group breakdown
  run_classic.py     nested cross-validation for the classic models
  mask_names.py      name masking with classla NER, writes whowrotethis/text_masked.csv
  run_bertic.py      BERTić: frozen embeddings + logistic regression, and fine-tuning
  report.py          summary tables and confusion matrix from the saved results
tests/               pytest checks for splits, features and Delta
notebooks/           EDA, models, evaluation
results/             metrics.csv, predictions/, figures
```

Raw texts and passages are used for analysis only and must not be redistributed. Re-run the steps below to rebuild `authorship_chunks.csv` after adding novels or editing `metadata.csv`.

## Setup

Requires Python 3.10+.

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

BERTić fine-tuning needs a GPU with at least 4 GB, or Google Colab. On Windows `pip install torch` gives a CPU-only build; for the GPU build run
`pip install --upgrade --force-reinstall --no-deps torch --index-url https://download.pytorch.org/whl/cu126`.

## Building the dataset

1. Put the novel files in `whowrotethis/texts/`, named as in the `file_name` column of `metadata.csv` (e.g. `BIH_ANDRIC_N1.pdf`). `.pdf` and `.txt` are supported.
2. Fill in `edition` and `variant` in `metadata.csv`. Set `start_after` / `end_before` to cut front and back matter: forewords, afterwords and blurbs are written by other people, often about the author by name. If the PDF lost or swapped letters, set `letter_repair` (e.g. `c>č c>ć z>ž dj>đ`).
3. Run from the `whowrotethis/` folder:

   **Windows**
   ```powershell
   cd whowrotethis
   python build_chunks.py --texts texts --meta metadata.csv --out authorship_chunks.csv
   ```

   **Linux / macOS**
   ```bash
   cd whowrotethis
   python3 build_chunks.py --texts texts --meta metadata.csv --out authorship_chunks.csv
   ```

The first run reads every PDF (several minutes) and stores the pages in `.cache/`; later runs take about a minute.

Options: `--words 300` (passage length), `--cap 400` (max passages per author, `0` = no cap). The script works on a partial collection and warns about missing files, scanned PDFs and authors with fewer than 3 novels.

Scanned PDFs without a text layer are skipped; run OCR first, e.g. `ocrmypdf -l hrv+srp+srp_latn+bos input.pdf output.pdf`.

## Dataset columns

| Column | Description |
|---|---|
| `chunk_id` | country, author, novel and passage number, e.g. `BIH_ANDRIC_N1_0000` |
| `author` | target variable (15 classes) |
| `country_group` | BiH / CRO / SRB by place of birth; analysis only, never a feature |
| `variant` | ekavian / ijekavian; analysis only, never a feature |
| `novel_id` | used for novel-level splits, never a feature |
| `title`, `year`, `edition` | novel metadata |
| `chunk_index`, `n_words` | position in novel, words per passage (300) |
| `text` | passage, Latin script |
| `text_normalised` | passage with variant markers normalised |

## Running the classic models

From the repository root:

```powershell
python -m src.run_classic                                  # all models, original text, all 3 outer folds
python -m src.run_classic --models delta svm --texts text text_normalised
python -m src.run_classic --split block --tag smoke         # pipeline test while authors have only 1 novel
python -m pytest tests
```

`--split novel` (default) leaves out authors with fewer than `--min-novels` novels (default 2). An author with two novels is kept and is missing from the test set of one fold; macro-F1 is taken over the authors present in the test fold. `--split block` cuts each novel into three contiguous blocks instead; train and test then share novels, so its scores are optimistic and only show that the code runs.

## Running BERTić and the report

```powershell
python -m src.mask_names                          # adds text_masked; re-run after build_chunks.py
python -m src.run_bertic --mode frozen --texts text text_normalised text_masked
python -m src.run_bertic --mode finetune --save   # fine-tuned models go to models/
python -m src.report                              # results/summary.csv, per_author_f1.csv, figures/
```

## Pipeline

- **Validation:** every novel has a fold (0, 1, 2) in `splits.csv`, one novel per author per fold. Each fold in turn is the test set (3 outer folds, 45 novel-level predictions); inside, the two remaining folds are the cross-validation folds for tuning. Fold 0 is the primary test fold for runs too expensive to repeat (BERTić fine-tuning). All preprocessing is fitted on training folds only.
- **BERTić input length:** a 300-word passage is 395–849 BERTić tokens (median about 470) and about 21% exceed the 512-token limit, unevenly by author (most for Marinković and Kiš). Truncation would cut more from some authors than others, so each passage is encoded in overlapping 512-token windows and the window outputs are averaged.
- **Models:** majority baseline, Burrows' Delta, logistic regression, linear SVM, random forest, BERTić frozen + logistic regression, BERTić fine-tuned, plus a country-group probe.
- **Metrics:** macro-F1 (main), accuracy, per-author F1, confusion matrix; passage and whole-novel level; original vs variant-normalised vs name-masked text.
