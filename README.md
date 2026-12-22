# Spot the Slot: Judol Spam Detection in Indonesian YouTube Comments

Deep Learning Final Project (COMP6826001). It detects comments that promote online gambling
(*judi online*, "judol") in Indonesian YouTube comments. The repo covers the whole pipeline:
collection → anonymization → human labeling → dataset and splits → models and experiments →
moderation app.

**Live app:** https://judol-spam-detection.streamlit.app/ (free hosting: if it has been idle it
may take a minute to wake up and download the model).

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env
```

Fill in `.env`:
- `YOUTUBE_API_KEY`: your restricted YouTube Data API v3 key
- `AUTHOR_HASH_SALT`: any long random string, **identical for both teammates**

## Pipeline (run every command from the repo root)

| Step | Command | Output |
|---|---|---|
| 1. Collect | `python -m src.collect.youtube_collector` | `data/raw/comments_*.csv` |
| 2. Labeling sheets | `python -m src.labeling.make_sheets` / `make_main_sheets` | `data/labeling/*.xlsx` |
| 3. Agreement | `python -m src.labeling.agreement --batch data/labeling/pilot_<stamp>` | `logs/` (kappa) |
| 4. Merge labels | `python -m src.labeling.merge_dataset` | `data/processed/dataset_v1.csv` |
| 5. Split | `python -m src.labeling.split_dataset` | `data/processed/splits/*.csv`, `logs/split_summary.md` |
| 6. Local models + table | `python -m src.models.run_all` (~10 min CPU) | `results/*.json`, `results/summary.md`, `results/figures/` |
| 7. IndoBERT (GPU) | `notebooks/indobert_kaggle.ipynb` on Kaggle (GPU T4), with `colab_bundle.zip` as a private input dataset | `results/indobert*.json`, `results/models/indobert_norm/` |
| 8. App | `streamlit run app/app.py` | moderation assistant in the browser |

`colab_bundle.zip` (the Kaggle upload bundle: training code + splits, contains comment text) is rebuilt with:
```bash
python -c "import zipfile,glob;z=zipfile.ZipFile('colab_bundle.zip','w');[z.write(f) for f in ['src/__init__.py','src/models/__init__.py','src/models/common.py','src/models/indobert.py']+glob.glob('data/processed/splits/*.csv')]"
```


## Deployment (Streamlit Community Cloud)

The model weights are not in this repo (too large). The deployed app downloads them from a
Hugging Face model repo on first start (`ensure_models()` in `app/app.py`).

1. Upload `results/models/indobert_norm/`, `results/models/char_cnn.pt` and
   `results/models/tfidf_lr.pkl` to a Hugging Face model repo (same folder layout).
2. On share.streamlit.io: New app -> this repo, branch `main`, main file `app/app.py`,
   Python 3.13. Dependencies come from `app/requirements.txt` (CPU-only PyTorch).
3. Advanced settings -> Secrets:
   ```toml
   HF_MODEL_REPO = "JoyPro/judol-spam-models"
   HF_TOKEN = "hf_..."             # Read token (the model repo is private)
   # YOUTUBE_API_KEY = "AIza..."   # only to enable the "YouTube video" tab
   ```

## Experiments

| ID | Question | How |
|---|---|---|
| Reference | How far does a classical model get? | TF-IDF char 2–5 + Logistic Regression |
| Baseline | Deep learning from scratch | char-CNN (`src/models/char_cnn.py`) |
| E1 | Does a pretrained Indonesian transformer help? | IndoBERT fine-tuning (Kaggle GPU) |
| E2 | Does synthetic obfuscation help with unseen disguises? | `--augment` |
| E3 | Does Unicode normalization help? | `--normalize` |
| E4 | Is our own data needed, or is Santika et al. enough? | `--train-source own / santika` |

Evaluation sets: `test` (in-distribution), `test_heldout_site` (gambling sites never seen in
training, all spam → recall), `test_ood` (non-Mobile-Legends videos). Threshold is picked on
`val` and frozen. char-CNN runs 5 seeds and IndoBERT 3 seeds (mean ± std). The app uses the model with the best validation PR-AUC (normalized IndoBERT).

## 30-day data rule (YouTube Developer Policies)

Comment text lives only in `data/` (git-ignored). Before each deadline:
```bash
python -m src.collect.refresh_dataset            # dry run
python -m src.collect.refresh_dataset --apply    # re-download by ID, drop deleted comments
python -m src.collect.purge_expired --delete     # delete old raw files and labeling sheets
python -m src.models.run_all                     # recompute numbers on the refreshed data
```
Deadlines: refresh by **15 Dec 2026** and again by **12 Jan 2027**.

- Never commit `data/`, `external/`, `.env`, `colab_bundle.zip` or `results/models/`.
- Usernames are never stored; `author_hash` is a salted hash. `@mentions`, channel links and phone numbers are masked.
- Never open links found in comments. Mask gambling site names in the report.
- The Santika et al. (2025) dataset is CC BY 4.0: cite it by DOI (10.5281/zenodo.15424844), do not redistribute it.

## Layout

```
configs/                     videos, video domains, heuristic ignore list
src/collect/                 collector, video suggester, anonymizer, refresh, 30-day purge
src/labeling/                heuristics, diagnose, sheets, agreement, merge, split
src/models/common.py         loading, normalization (E3), augmentation (E2), metrics
src/models/tfidf_lr.py       classical reference
src/models/char_cnn.py       deep learning baseline + E2/E3/E4
src/models/indobert.py       E1 (run on Kaggle GPU)
src/models/analyze.py        comparison table, curves, error analysis
app/app.py                   Streamlit entry point (page setup + navigation)
app/shared.py                model loading, scoring, settings shared by the pages
app/views/                   pages: moderation (the tool), about, results
notebooks/indobert_kaggle.ipynb  runs indobert.py on Kaggle
tests/smoke_test.py          offline end-to-end test with invented comments
```
