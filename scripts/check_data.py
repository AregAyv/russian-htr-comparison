import csv
import statistics
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import Charset, make_loader, resolve_image_root
from src.device import device_name, pick_device

DATA = ROOT/"data"/"cyrillic_handwriting"
REPORTS = ROOT/"reports"
CONFIG = ROOT/"configs"/"crnn.yaml"

#increase if you want faster speed test and have good computer
BATCH_SIZE = 32  

#calculate min number of steps
def required_steps(text):
    steps = len(text)

    #Number of letters repeats in label
    for i in range(1, len(text)):
        if text[i] == text[i - 1]:
            steps += 1

    return steps


def check_widths(rows, height, max_width):
    #How many labels fit into the CTC output for
    # different width downsampling factors (2, 4, 8, 16)
    widths = []

    for r in rows:
        w = round(int(r['width']) * height / int(r['height']))
        widths.append(min(w, max_width))

    print(f"\n3. Widths: min {min(widths)}, median {statistics.median(widths):.0f}, "
          f"max {max(widths)}")

    for factor in [2, 4, 8, 16]:
        too_long = 0

        for w, r in zip(widths, rows):
            if w // factor < required_steps(r['text']):
                too_long += 1

        print(f"   width / {factor:<2}: {too_long:5} ({too_long / len(rows):.2%})")


def save_batch_picture(batch, charset, path, n=12):
    n = min(n, len(batch['texts']))
    fig, axes = plt.subplots(n, 1, figsize=(10, 1.3 * n))

    for i in range(n):
        w = int(batch['widths'][i])
        img = 1 - batch['images'][i, 0, :, :w].numpy()

        length = int(batch['target_lengths'][i])
        text = charset.decode(batch['targets'][i, :length].tolist())

        if text == batch['texts'][i]:
            status = "OK"
        else:
            status = "MISMATCH"

        axes[i].imshow(img, cmap="gray", vmin=0, vmax=1)
        axes[i].set_title(f"{text!r}  [{status}]", fontsize=10, loc="left")
        axes[i].axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close(fig)


def main():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    height = config['height']
    max_width = config['max_width']

    csv_path = DATA/"splits.csv"
    image_root = resolve_image_root()
    device = pick_device()

    print(f"torch {torch.__version__}, {device_name(device)}, "
          f"height {height}, max width {max_width}")

    #assigns every letter in alphabet a number
    charset = Charset.from_file(DATA/"charset.txt")

    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    #checks if every label can be encoded and decoded 
    unknown = []
    mismatches = []

    for r in rows:
        text = r['text']

        try:
            ids = charset.encode(text)
        except ValueError:
            #if letter is not in charset
            unknown.append(r)
            continue

        if charset.decode(ids) != text:
            mismatches.append(r)

    print(f"\n1. Charset: {len(charset)} classes, unknown characters: {len(unknown)}, "
          f"mismatches: {len(mismatches)}")

    if unknown:
        all_missing = set()

        for r in unknown:
            all_missing |= set(r['text']) - set(charset.chars)
        print(f"   missing: {sorted(all_missing)}")

    for r in unknown[:5] + mismatches[:5]:
        print(f"   {r['image']}: {r['text']!r}")

    #check train/val/test sizes
    print("\n2. Splits")

    for split in ['train', 'val', 'test_in', 'test_out']:
        count = 0

        for r in rows:
            if r['split'] == split:
                count += 1

        print(f"   {split:9} {count}")

    # call the function for us to pick right factor after
    check_widths(rows, height, max_width)
    #we picked factor = 4

    # test run on small batch=32
    for split, augment in [('train', True), ('val', False)]:
        loader = make_loader(csv_path, split, charset, image_root,
                             batch_size=BATCH_SIZE, augment=augment,
                             height=height, max_width=max_width)

        batch = next(iter(loader))
        images = batch['images'].to(device)

        print(f"\n4. {split}: images {tuple(images.shape)} on {images.device}, "
              f"values {images.min():.2f}..{images.max():.2f}, "
              f"targets {tuple(batch['targets'].shape)}")

        REPORTS.mkdir(exist_ok=True)
        save_batch_picture(batch, charset, REPORTS/f"data_check_{split}.png")

        n_batches = 20
        start = time.time()

        for i, _ in enumerate(loader):
            if i + 1 == n_batches:
                break

        per_batch = (time.time() - start) / n_batches

        print(f"   picture: reports/data_check_{split}.png, "
              f"speed: {per_batch * 1000:.0f} ms per batch "
              f"(~{per_batch * len(loader):.0f} s per epoch)")


if __name__ == "__main__":
    main()