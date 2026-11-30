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
  texts/             novel files (private repository only; do not redistribute)
notebooks/           EDA, models, evaluation
src/                 shared code (features, splits, models)
results/             figures and metric tables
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

BERTić fine-tuning needs a GPU; it can be run on Google Colab.

## Building the dataset

1. Put the novel files in `whowrotethis/texts/`, named as in the `file_name` column of `metadata.csv` (e.g. `BIH_ANDRIC_N1.pdf`). `.pdf` and `.txt` are supported.
2. Fill in `edition` and `variant` in `metadata.csv`. Optionally set `start_after` / `end_before` to cut front and back matter.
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

## Pipeline

- **Validation:** one held-out novel per author as the test set; cross-validation folds hold out one novel per author; all preprocessing fitted on training folds only.
- **Models:** majority baseline, Burrows' Delta, logistic regression, linear SVM, random forest, BERTić frozen + logistic regression, BERTić fine-tuned, plus a country-group probe.
- **Metrics:** macro-F1 (main), accuracy, per-author F1, confusion matrix; passage and whole-novel level; original vs variant-normalised vs name-masked text.
