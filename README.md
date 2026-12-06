# Russian handwritten text recognition: CNN vs CRNN vs Transformer

Master's thesis project. Compares deep learning architectures for recognising
handwritten Russian words and short phrases on the
[Cyrillic Handwriting Dataset](https://www.kaggle.com/datasets/constantinwerner/cyrillic-handwriting-dataset).

## Project structure

```
configs/        experiment settings, one YAML file per model
data/           prepared annotations: splits.csv, charset.txt and reports
                (the images themselves stay in the kagglehub cache)
reports/        dataset reports, summary tables and training curves
runs/           one folder per training run (not in git: weights are large)
scripts/        everything that is run from the command line
src/            code imported by the scripts
  data.py         charset, image loading, augmentations, batching
  models.py       model architectures
  metrics.py      CER, WER, accuracy and error analysis
  evaluation.py   loss, decoding and evaluation shared by train.py and evaluate.py
  device.py       picks CUDA / Apple GPU (MPS) / CPU
```

All scripts are run **from the project root**.

## Setup

Python 3.11+ with a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
.venv\Scripts\Activate.ps1         # Windows PowerShell
```

Install **PyTorch first**, then the rest:

- **macOS (Apple Silicon):** `pip install torch==2.15.0`
- **Windows / Linux with an NVIDIA GPU:** use the command from
  <https://pytorch.org/get-started/locally/> (Stable, Pip, CUDA).
  A plain `pip install torch` on Windows installs a CPU-only build.

```bash
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available() or torch.backends.mps.is_available())"
```

The last line must print `True`.

## Data

The dataset is downloaded automatically by `kagglehub` on first use (a Kaggle
API token may be needed: Kaggle -> Settings -> API -> Create New Token, saved as
`~/.kaggle/kaggle.json`, on Windows `C:\Users\<name>\.kaggle\kaggle.json`).
To use a copy stored elsewhere, set the environment variable `HTR_IMAGE_ROOT`
to the folder that contains `train/` and `test/`:

```bash
export HTR_IMAGE_ROOT=/path/to/dataset          # macOS / Linux
$env:HTR_IMAGE_ROOT = "D:\path\to\dataset"      # Windows PowerShell
```

`data/cyrillic_handwriting/splits.csv` and `charset.txt` are in the repository,
so every machine uses exactly the same train / val / test split. They were built with:

```bash
python scripts/inspect_dataset.py     # overview of the raw dataset -> reports/
python scripts/clean_cyrillic.py      # remove broken records -> clean.csv
python scripts/make_splits.py         # ё -> е, group-wise split -> splits.csv, charset.txt
python scripts/check_data.py          # sanity check of the data pipeline -> reports/
```

Only `check_data.py` is worth running on a new machine: it checks that the images
are found and the data pipeline works.

| split | images | source |
|---|---|---|
| train | 58 806 | original train |
| val | 6 647 | original train, separate groups of writers' files |
| test_in | 6 831 | original train, other separate groups |
| test_out | 1 544 | original test (different kind of documents) |

## Training

All settings of an experiment are in its config file (`configs/crnn.yaml`).

```bash
# one run, saved to runs/<config>_s<seed>, here runs/crnn_s42
python scripts/train.py --config configs/crnn.yaml

# the same experiment with other seeds
python scripts/train.py --config configs/crnn.yaml --seed 43
python scripts/train.py --config configs/crnn.yaml --seed 44

# quick smoke test (delete runs/smoke afterwards)
python scripts/train.py --run-name smoke --epochs 1 --max-train-batches 20

# continue an interrupted run
python scripts/train.py --run-name crnn_s42 --resume
```

Three seeds in one command:

```bash
for s in 42 43 44; do python scripts/train.py --config configs/crnn.yaml --seed $s; done      # macOS / Linux
```
```powershell
foreach ($s in 42,43,44) { python scripts/train.py --config configs/crnn.yaml --seed $s }     # Windows
```

Command-line options: `--config`, `--seed`, `--run-name`, `--resume`, and
`--epochs`, `--max-train-batches` for quick tests.
On NVIDIA GPUs mixed precision is enabled automatically.

Each run folder contains `config.json`, `history.csv` (one row per epoch),
`best.pt` (best val CER), `last.pt` (for `--resume`) and `results.json`
(metrics of `best.pt` on all splits).

## Evaluation and results

```bash
python scripts/evaluate.py crnn_s42     # best.pt on val, test_in, test_out
python scripts/summarize.py             # all runs -> reports/summary*.csv and training curves
```

`evaluate.py` writes to the run folder:
- `eval_best.json` — all metrics;
- `eval_analysis.txt` — error types, most frequent confusions, CER by label length;
- `eval_errors_<split>.txt` — examples of wrong predictions.

`summarize.py` groups runs by experiment (`crnn_s42`, `crnn_s43`, ... -> `crnn`)
and reports mean ± std over seeds.

### Metrics

- **CER / WER** — character / word error rate over the whole set
  (total edits / total length).
- **acc** — share of labels recognised exactly.
- **\*_norm** — the same, ignoring spaces around punctuation
  (`30. 08. 2004` = `30.08.2004`), which the dataset annotates inconsistently.
- **sub / del / ins** — CER split into substituted, missed and extra characters.
- **CER by length** — for labels of 1–5, 6–10 and 11+ characters.
