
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

# The project root must be added to sys.path BEFORE importing from src,
# otherwise Python cannot find the src package (ModuleNotFoundError).
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import Charset, make_loader, resolve_image_root  # noqa: E402
from src.device import device_name, pick_device  # noqa: E402

DATA = ROOT / "data" / "cyrillic_handwriting"
REPORTS = ROOT / "reports"
CONFIG = ROOT / "configs" / "crnn.yaml"

#calculate min number of steps req. for CTC
def required_steps(text):
    #Number of letters repeats in label
    repeats = sum(a == b for a, b in zip(text, text[1:]))
    return len(text) + repeats

def check_widths(rows, height, max_width):
    #How many labels fit into the CTC output for
    # different width downsampling factors (2, 4, 8, 16)
    widths = []
    for r in rows:
        # width after resizing the image
        w = round(int(r["width"]) * height / int(r["height"]))
        widths.append(min(w, max_width))

    print(f"\n3. Widths after resizing to height {height}: "
          f"min {min(widths)}, median {statistics.median(widths):.0f}, max {max(widths)}")
    squeezed = sum(1 for w in widths if w >= max_width)
    if squeezed:
        print(f"   {squeezed} images are wider than {max_width} and get squeezed")

    print("   Labels that do NOT fit into the CTC output:")
    for factor in (2, 4, 8, 16):
        too_long = 0
        for w, r in zip(widths, rows):
            if w // factor < required_steps(r["text"]):
                too_long += 1
        print(f"     width / {factor:<2d}: {too_long:5d} ({too_long / len(rows):.2%})")


def save_batch_picture(batch, charset, path, n=12):
    n = min(n, len(batch["texts"]))
    fig, axes = plt.subplots(n, 1, figsize=(10, 1.3 * n))
    for i, ax in enumerate(axes):
        w = int(batch["widths"][i])
        img = 1.0 - batch["images"][i, 0, :, :w].numpy()
        length = int(batch["target_lengths"][i])
        decoded = charset.decode(batch["targets"][i, :length].tolist())
        ok = "OK" if decoded == batch["texts"][i] else "MISMATCH"
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{decoded!r}  [{ok}]", fontsize=10, loc="left")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close(fig)
    print(f"   saved {path}")


def main():
    # preprocessing must match training, so it is taken from the training config
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    height = config["height"]
    max_width = config["max_width"]
    csv_path = DATA / "splits.csv"
    batch_size = 32  # only for the sample batch, the picture and the speed test
    image_root = resolve_image_root()

    device = pick_device()
    print(f"torch {torch.__version__}, device: {device_name(device)}")
    #We don't need this
    # print(f"images: {image_root}")
    print(f"preprocessing from {CONFIG.name}: height {height}, max width {max_width}")


    #assigns every letter in alphabet a number
    charset = Charset.from_file(DATA / "charset.txt")
    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"\n1. Charset: {len(charset.chars)} characters + blank = {len(charset)} classes")

    #checks if every label can be encoded and decoded back
    unknown = []
    mismatches = []
    for r in rows:
        text = r["text"]
        try:
            ids = charset.encode(text)
        except ValueError:
            #if letter is not in charset
            missing = sorted(set(text) - set(charset.chars))
            unknown.append((r["image"], text, missing))
            continue
        if charset.decode(ids) != text:
            mismatches.append((r["image"], text))

    print(f"   labels with unknown characters: {len(unknown)}")
    if unknown:
        all_missing = sorted({c for _, _, missing in unknown for c in missing})
        print(f"   missing from the charset: {all_missing}")
        for image, text, missing in unknown[:5]:
            print(f"      {image}: {text!r}  (missing {missing})")
    print(f"   encode/decode mismatches: {len(mismatches)}")
    for image, text in mismatches[:5]:
        print(f"      {image}: {text!r}")

    #check if train/val/test split is done as planned
    print("\n2. Split sizes")
    for s in ("train", "val", "test_in", "test_out"):
        print(f"   {s:9s} {sum(r['split'] == s for r in rows)}")

    # call the function for us to pick right factor after
    check_widths(rows, height, max_width)
    #we picked factor = 4


    # test run on small batch
    for split, augment in (("train", True), ("val", False)):
        print(f"\n4. Loader '{split}' (augment={augment})")
        loader = make_loader(csv_path, split, charset, image_root, batch_size=batch_size,
                             augment=augment, height=height, max_width=max_width)
        batch = next(iter(loader))
        imgs = batch["images"]
        print(f"   images {tuple(imgs.shape)}, values {imgs.min():.2f}..{imgs.max():.2f}")
        print(f"   targets {tuple(batch['targets'].shape)}, lengths {batch['target_lengths'].tolist()[:10]}...")
        print(f"   moved to {device}: {imgs.to(device).device}")

        print("\n5. Picture")
        REPORTS.mkdir(exist_ok=True)
        save_batch_picture(batch, charset, REPORTS / f"data_check_{split}.png")


        print("\n6. Speed")
        start, n_batches = time.time(), 20
        for i, _ in enumerate(loader):
            if i + 1 == n_batches:
                break
        per_batch = (time.time() - start) / n_batches
        print(f"   {per_batch * 1000:.0f} ms per batch of {batch_size} "
              f"-> about {per_batch * len(loader):.0f} s per epoch with num_workers=0")


if __name__ == "__main__":
    main()
