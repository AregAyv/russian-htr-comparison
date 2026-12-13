import json
import os
import sys
from pathlib import Path

# less GPU memory fragmentation, must be set before importing torch.
# Without it 6 GB fill up and training gets ~10x slower on Windows
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import torch
from torch import nn

# The project root must be added to sys.path BEFORE importing from src
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import Charset, make_loader, resolve_image_root
from src.device import device_name, pick_device
from src.evaluation import evaluate, load_checkpoint, measure_speed, write_errors
from src.metrics import error_analysis
from src.models import count_parameters

DATA = ROOT/"data"/"cyrillic_handwriting"
SPLITS = ['val', 'test_in', 'test_out']
BATCH_SIZE = 64
NUM_WORKERS = 4


def write_analysis(path, analysis):
    # Readable version of the error analysis of every split
    with open(path, "w", encoding="utf-8") as f:
        for split, a in analysis.items():
            f.write(f"===== {split}\n")
            f.write(f"substitutions {a['sub_rate']:.4f}  deletions {a['del_rate']:.4f}  "
                    f"insertions {a['ins_rate']:.4f}  (share of reference characters)\n\n")

            f.write("CER by label length:\n")
            for name, g in a['cer_by_length'].items():
                f.write(f"  {name:6s} chars  CER {g['cer']:.4f}  ({g['samples']} labels)\n")

            f.write("\nMost frequent substitutions (true -> predicted):\n")
            for pair, n in a['top_substitutions']:
                f.write(f"  {pair}  {n}\n")

            f.write("\nMost often missed characters:\n")
            for ch, n in a['top_deleted']:
                f.write(f"  {ch!r}  {n}\n")

            f.write("\nMost often added characters:\n")
            for ch, n in a['top_inserted']:
                f.write(f"  {ch!r}  {n}\n")

            f.write("\n")


def main():
    # Which run to evaluate: python scripts/evaluate.py <run name>
    if len(sys.argv) != 2:
        sys.exit("Usage: python scripts/evaluate.py <run name>   (a folder inside runs/)")

    run = sys.argv[1]
    run_dir = ROOT/"runs"/run
    ckpt = run_dir/"best.pt"

    if not ckpt.exists():
        sys.exit(f"Checkpoint not found: {ckpt}")

    # Load the trained model. Charset and settings come from the checkpoint itself,
    # so the model is used exactly as it was trained
    device = pick_device()
    amp = device.type == "cuda"  # mixed precision only on NVIDIA GPUs, as in training

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True  # as in training
    model, charset, config, state = load_checkpoint(ckpt, device)

    print(f"Run: {run_dir}\nCheckpoint: {ckpt.name} (epoch {state['epoch']}), "
          f"model {state['model_name']}, {count_parameters(model) / 1e6:.2f}M parameters")
    print(f"Device: {device_name(device)}, mixed precision: {amp}")

    # CTC loss is needed only to report the loss on each split
    image_root = resolve_image_root()
    criterion = nn.CTCLoss(blank=Charset.BLANK, zero_infinity=True)

    # Same image preprocessing as in training (height and max width from the run's config)
    loader_kw = dict(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
                     height=config.get("height", 64), max_width=config.get("max_width", 1024),
                     pin_memory=device.type == "cuda")

    # Description of the model; metrics of every split are added below
    results = {
        "run": run,
        "checkpoint": "best",
        "epoch": state['epoch'],
        "model": state['model_name'],
        "parameters": count_parameters(model),
        "device": device_name(device),
        "mixed_precision": amp,
    }

    # Evaluate on every split: metrics into results, wrong predictions into a text file
    analysis = {}

    print(f"\n{'split':9s} {'CER':>7s} {'CERnorm':>8s} {'WER':>7s} {'WERnorm':>8s} {'acc':>7s} "
          f"{'img/s':>7s} {'sub':>7s} {'del':>7s} {'ins':>7s}")

    for split in SPLITS:
        loader = make_loader(DATA/"splits.csv", split, charset, image_root, **loader_kw)
        metrics, preds, refs = evaluate(model, loader, charset, criterion, device, amp)
        metrics['img_per_s'] = measure_speed(model, loader, device, amp)
        results[split] = metrics
        write_errors(run_dir/f"eval_errors_{split}.txt", preds, refs)

        # Error types, confusions and CER by label length
        a = error_analysis(preds, refs)
        analysis[split] = a

        for key in ['sub_rate', 'del_rate', 'ins_rate']:
            metrics[key] = a[key]

        for name, g in a['cer_by_length'].items():
            metrics[f"cer_len_{name}"] = g['cer']

        print(f"{split:9s} {metrics['cer']:7.4f} {metrics['cer_norm']:8.4f} {metrics['wer']:7.4f} "
              f"{metrics['wer_norm']:8.4f} {metrics['acc']:7.4f} {metrics['img_per_s']:7.0f} "
              f"{a['sub_rate']:7.4f} {a['del_rate']:7.4f} {a['ins_rate']:7.4f}")

    write_analysis(run_dir/"eval_analysis.txt", analysis)

    # Save all results; summarize.py reads this file
    out = run_dir/"eval_best.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\nSaved {out} and {run_dir/'eval_analysis.txt'}")


if __name__ == "__main__":
    main()