# Russian handwritten text recognition: CNN vs CRNN vs Transformer

Master's thesis project. Compares deep learning architectures for recognising
handwritten Russian words and short phrases on the
[Cyrillic Handwriting Dataset](https://www.kaggle.com/datasets/constantinwerner/cyrillic-handwriting-dataset).

## Project structure

```
configs/        experiment settings, one YAML file per experiment
data/           prepared annotations: splits.csv, charset.txt and reports
                (the images themselves stay in the kagglehub cache)
reports/        dataset overview; summary tables and curves (made by summarize.py)
runs/           one folder per training run (not in git: weights are large)
scripts/        everything that is run from the command line
src/            code imported by the scripts
  data.py         charset, image loading, augmentations, batching
  models.py       the three models
  metrics.py      CER, WER, accuracy and error analysis
  evaluation.py   loss, decoding, evaluation and speed measurement
  device.py       picks CUDA / Apple GPU (MPS) / CPU
```

All scripts are run **from the project root**.

## Models

All three models share the same convolutional part (VGG-like, image height
64 -> 4, width / 4) and are trained with CTC loss. They differ only in how the
sequence of image columns is processed, and have about the same size (~10M parameters).

| model | after the CNN | context of one step | config |
|---|---|---|---|
| CRNN (Shi et al., 2015) | 2-layer bidirectional LSTM | whole line | `configs/crnn.yaml` |
| CNN | 8 residual 1D convolution blocks | ~33 neighbouring steps | `configs/cnn.yaml` |
| Transformer | 4-layer Transformer encoder + sin/cos positions | whole line | `configs/transformer.yaml` |

All experiments use the same training settings (AdamW, lr 0.001, 1 warmup epoch,
cosine decay, 40 epochs, batch 64). `configs/transformer_tuned.yaml` is the same
Transformer with its own settings (lr 0.0005, 60 epochs), to check how much the
Transformer gains from tuning.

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

All settings of an experiment are in its config file.

```bash
# one run, saved to runs/<config>_s<seed>, e.g. runs/crnn_s42
python scripts/train.py --config configs/crnn.yaml
python scripts/train.py --config configs/cnn.yaml
python scripts/train.py --config configs/transformer.yaml

# the same experiment with another seed
python scripts/train.py --config configs/crnn.yaml --seed 43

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
foreach ($s in 42,43,44) { python scripts/train.py --config configs/crnn.yaml --seed $s 2> runs\crnn_s${s}_err.txt }     # Windows
```

Command-line options: `--config`, `--seed`, `--run-name`, `--resume`, and
`--epochs`, `--max-train-batches` for quick tests.
On NVIDIA GPUs mixed precision is enabled automatically.

Each run folder contains `config.json`, `history.csv` (one row per epoch),
`best.pt` (best val CER), `last.pt` (for `--resume`) and `results.json`
(metrics of `best.pt` on all splits).

### Long runs on Windows

- **Ctrl+C** stops a run; the last finished epoch is kept and `--resume` continues
  from it. After a power cut or a crash `--resume` works the same way.
- **Turn off QuickEdit** in PowerShell (right-click the title bar -> Properties ->
  Options -> QuickEdit Mode). Otherwise a click in the window pauses the program.
- **GPU memory.** `train.py` and `evaluate.py` set
  `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`, which keeps memory from
  fragmenting. Also set NVIDIA Control Panel -> Manage 3D settings ->
  *CUDA - Sysmem Fallback Policy* -> *Prefer No Sysmem Fallback*: when the 6 GB
  are full, the driver otherwise moves data to normal RAM and training becomes ~10x slower.
- **Close other programs** that use the GPU (browser, games, Telegram) during training.
- **Windows Defender** can slow down reading the ~75 000 image files: add
  `C:\Users\<name>\.cache\kagglehub` to its exclusions.
- `2> runs\<name>_err.txt` sends the progress bar and any error to a file; the
  epoch lines stay on the screen. (`2>&1` in Windows PowerShell 5.1 shows the
  progress bar as red error messages.)

## Evaluation and results

```bash
python scripts/evaluate.py crnn_s42     # best.pt on val, test_in, test_out
python scripts/summarize.py             # all runs -> reports/summary*.csv and training curves
```

`evaluate.py` writes to the run folder:
- `eval_best.json` — all metrics and model speed;
- `eval_analysis.txt` — error types, most frequent confusions, CER by label length;
- `eval_errors_<split>.txt` — examples of wrong predictions.

`summarize.py` groups runs by experiment (`crnn_s42`, `crnn_s43`, ... -> `crnn`)
and reports mean ± std over seeds.

### Speed and training time

- **img/s** — images per second of the model alone (no data loading), batch 64,
  on test_in. Measured after a warm-up pass, best of 3 runs.
- **training time** — fastest epoch x number of epochs. Slowdowns caused by other
  programs or the GPU can only add time, so the fastest epoch is the model's real speed.

Speed depends on the machine and its state, so compare models only with
numbers measured in one session.

### Metrics

- **CER / WER** — character / word error rate over the whole set
  (total edits / total length).
- **acc** — share of labels recognised exactly.
- **\*_norm** — the same, ignoring spaces around punctuation
  (`30. 08. 2004` = `30.08.2004`), which the dataset annotates inconsistently.
- **sub / del / ins** — CER split into substituted, missed and extra characters.
- **CER by length** — for labels of 1–5, 6–10 and 11+ characters.

### Results

RTX 2060. CER in %, mean ± std over seeds; speed measured in one session.

| experiment | seeds | CER val | CER test_in | CER test_out | img/s | training time |
|---|---|---|---|---|---|---|
| CRNN | 3 | **8.80 ± 0.20** | **11.77 ± 0.16** | **13.87 ± 0.21** | 2054 | 1.4 h |
| Transformer, tuned | 1 | 9.87 | 13.35 | 17.07 | 2257 | 2.0 h (60 epochs) |
| Transformer | 1 | 11.26 | 14.74 | 18.97 | 2254 | 1.3 h |
| CNN | 3 | 11.87 ± 0.17 | 15.46 ± 0.06 | 18.62 ± 0.11 | 2305 | 1.2 h |

`python scripts/thesis_materials.py` makes the full results table, error-type and
length charts, the most frequent confusions and example predictions in `reports/thesis/`.