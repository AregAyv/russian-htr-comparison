import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset, Sampler


KAGGLE_DATASET = "constantinwerner/cyrillic-handwriting-dataset"


# Folder with the dataset images. splits.csv stores paths relative to it.
# Order: given path -> $HTR_IMAGE_ROOT -> kagglehub cache (downloads if missing)
def resolve_image_root(path=None):
    path = path or os.environ.get("HTR_IMAGE_ROOT")
    if path:
        root = Path(path).expanduser().resolve()
    else:
        import kagglehub
        root = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    if not root.is_dir():
        raise FileNotFoundError(f"Image folder not found: {root}")
    return root


# Characters <-> ids. Id 0 is the CTC blank, real characters start at 1
class Charset:
    BLANK = 0

    def __init__(self, chars):
        if len(set(chars)) != len(chars):
            raise ValueError("Charset contains duplicate characters")
        self.chars = chars
        self.char_to_id = {c: i + 1 for i, c in enumerate(chars)}

    @classmethod
    def from_file(cls, path):
        # strip only newlines: space is a character of the charset
        return cls(Path(path).read_text(encoding="utf-8").rstrip("\n"))

    # number of classes: characters + blank
    def __len__(self):
        return len(self.chars) + 1

    def encode(self, text):
        try:
            return [self.char_to_id[c] for c in text]
        except KeyError as e:
            raise ValueError(f"Character {e.args[0]!r} is not in the charset (text: {text!r})") from None

    # ids -> text as is (for labels)
    def decode(self, ids):
        return "".join(self.chars[i - 1] for i in ids if i != self.BLANK)

    # model output -> text: merge repeats, then drop blanks
    def ctc_decode(self, ids):
        out, prev = [], None
        for i in ids:
            if i != prev and i != self.BLANK:
                out.append(self.chars[i - 1])
            prev = i
        return "".join(out)


# Opens an image in grayscale; transparent background becomes white
def load_image(path):
    with Image.open(path) as im:
        im.load()
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            background = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(background, im)
        return im.convert("L")


# Height -> 64 keeping proportions; wider than max_width -> squeezed horizontally
def resize_to_height(img, height=64, max_width=1024):
    w, h = img.size
    new_w = max(1, round(w * height / h))
    new_w = min(new_w, max_width)
    return img.resize((new_w, height), Image.BILINEAR)


# Random distortions for training images; each one is applied with probability p
class Augment:
    def __init__(self, p=0.3, max_angle=5.0, max_shear=0.3):
        self.p = p
        self.max_angle = max_angle
        self.max_shear = max_shear

    def __call__(self, img):
        # new corners are filled with the typical background colour, not white
        fill = int(np.median(np.asarray(img)))
        if random.random() < self.p:
            img = self._shear(img, random.uniform(-self.max_shear, self.max_shear), fill)
        if random.random() < self.p:
            angle = random.uniform(-self.max_angle, self.max_angle)
            img = img.rotate(angle, resample=Image.BILINEAR, expand=True, fillcolor=fill)
        if random.random() < self.p:
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.6, 1.4))
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.8, 1.2))
        if random.random() < self.p * 0.5:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.0)))
        return img

    # slant of the handwriting; the image is widened so the text is not cut off
    @staticmethod
    def _shear(img, s, fill=255):
        w, h = img.size
        new_w = w + int(abs(s) * h)
        c = s * h if s < 0 else 0.0
        return img.transform((new_w, h), Image.AFFINE, (1, -s, c, 0, 1, 0),
                             resample=Image.BILINEAR, fillcolor=fill)


# One split of splits.csv. Item = (image (1, H, W) with ink = 1 and background = 0,
# character ids, original text)
class HandwritingDataset(Dataset):
    def __init__(self, csv_path, split, charset, image_root, height=64, max_width=1024,
                 augment=False):
        splits = {split} if isinstance(split, str) else set(split)
        root = Path(image_root)
        with open(csv_path, encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["split"] in splits]
        if not rows:
            raise ValueError(f"No records for split(s) {sorted(splits)} in {csv_path}")

        self.paths = [Path(r["image"]) if Path(r["image"]).is_absolute() else root / r["image"]
                      for r in rows]
        self.texts = [r["text"] for r in rows]
        # width after resizing, computed from the csv without opening images (for bucketing)
        self.widths = [min(max_width, max(1, round(int(r["width"]) * height / int(r["height"]))))
                       for r in rows]
        # unknown characters fail here, not in the middle of training
        self.targets = [charset.encode(t) for t in self.texts]
        self.charset = charset
        self.height = height
        self.max_width = max_width
        self.augment = Augment() if augment else None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = load_image(self.paths[i])
        if self.augment is not None:
            img = self.augment(img)
        img = resize_to_height(img, self.height, self.max_width)
        arr = 1.0 - np.asarray(img, dtype=np.float32) / 255.0  # invert: zero padding = empty paper
        image = torch.from_numpy(arr).unsqueeze(0)
        target = torch.tensor(self.targets[i], dtype=torch.long)
        return image, target, self.texts[i]


# Batches of images with similar width, so there is almost no padding.
# Train: shuffle -> pools of 50 batches -> sort by width inside a pool -> cut into
# batches -> shuffle the batches. Evaluation: just sorted by width
class BucketBatchSampler(Sampler):
    def __init__(self, widths, batch_size, shuffle=True, pool_batches=50, seed=0):
        self.widths = widths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.pool = batch_size * pool_batches
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        idx = list(range(len(self.widths)))
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            self.epoch += 1
            rng.shuffle(idx)
            batches = []
            for start in range(0, len(idx), self.pool):
                pool = sorted(idx[start:start + self.pool], key=self.widths.__getitem__)
                batches += [pool[i:i + self.batch_size] for i in range(0, len(pool), self.batch_size)]
            rng.shuffle(batches)
        else:
            idx.sort(key=self.widths.__getitem__)
            batches = [idx[i:i + self.batch_size] for i in range(0, len(idx), self.batch_size)]
        yield from batches

    def __len__(self):
        return (len(self.widths) + self.batch_size - 1) // self.batch_size


# Pads images with zeros to the widest one (rounded up to a multiple of 32)
# and labels to the longest one
def collate_batch(batch, pad_to_multiple=32):
    images, targets, texts = zip(*batch)
    widths = torch.tensor([im.shape[-1] for im in images])
    max_w = int(widths.max())
    max_w = (max_w + pad_to_multiple - 1) // pad_to_multiple * pad_to_multiple
    height = images[0].shape[1]

    padded = torch.zeros(len(images), 1, height, max_w)
    for i, im in enumerate(images):
        padded[i, :, :, : im.shape[-1]] = im

    target_lengths = torch.tensor([len(t) for t in targets])
    padded_targets = torch.zeros(len(targets), int(target_lengths.max()), dtype=torch.long)
    for i, t in enumerate(targets):
        padded_targets[i, : len(t)] = t

    return {
        "images": padded,                  # (B, 1, H, W_max)
        "widths": widths,                  # real widths before padding
        "targets": padded_targets,         # (B, L_max)
        "target_lengths": target_lengths,  # real label lengths
        "texts": list(texts),
    }


# DataLoader for one split; train is shuffled, other splits are not
def make_loader(csv_path, split, charset, image_root, batch_size=64, augment=False,
                num_workers=0, height=64, max_width=1024, pin_memory=False, seed=0):
    dataset = HandwritingDataset(csv_path, split, charset, image_root, height=height,
                                 max_width=max_width, augment=augment)
    sampler = BucketBatchSampler(dataset.widths, batch_size, shuffle=split == "train", seed=seed)
    return DataLoader(dataset, batch_sampler=sampler, num_workers=num_workers,
                      collate_fn=collate_batch, pin_memory=pin_memory,
                      persistent_workers=num_workers > 0)