import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset, Sampler


KAGGLE_DATASET = "constantinwerner/cyrillic-handwriting-dataset"


# image folder: arg, $HTR_IMAGE_ROOT or kagglehub
def resolve_image_root(path=None):
    if not path:
        path = os.environ.get("HTR_IMAGE_ROOT")

    if path:
        root = Path(path).expanduser().resolve()
    else:
        import kagglehub
        root = Path(kagglehub.dataset_download(KAGGLE_DATASET))

    if not root.is_dir():
        raise FileNotFoundError(f"Image folder not found: {root}")

    return root


# characters <-> ids, 0 is blank
class Charset:
    BLANK = 0

    def __init__(self, chars):
        if len(set(chars)) != len(chars):
            raise ValueError("Charset contains duplicate characters")

        self.chars = chars
        self.char_to_id = {}
        for i, c in enumerate(chars):
            self.char_to_id[c] = i + 1

    @classmethod
    def from_file(cls, path):
        # space is a character too
        return cls(Path(path).read_text(encoding="utf-8").rstrip("\n"))

    # characters + blank
    def __len__(self):
        return len(self.chars) + 1

    def encode(self, text):
        ids = []
        for c in text:
            if c not in self.char_to_id:
                raise ValueError(f"Character {c!r} is not in the charset (text: {text!r})")
            ids.append(self.char_to_id[c])
        return ids

    # ids -> text (for labels)
    def decode(self, ids):
        out = []
        for i in ids:
            if i != self.BLANK:
                out.append(self.chars[i - 1])
        return "".join(out)

    # merge repeats, drop blanks
    def ctc_decode(self, ids):
        out = []
        prev = None
        for i in ids:
            if i != prev and i != self.BLANK:
                out.append(self.chars[i - 1])
            prev = i
        return "".join(out)


# grayscale, transparent -> white
def load_image(path):
    with Image.open(path) as im:
        im.load()

        transparent = im.mode in ['RGBA', 'LA'] or (im.mode == "P" and "transparency" in im.info)
        if transparent:
            im = im.convert("RGBA")
            background = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(background, im)

        return im.convert("L")


# height 64, keep proportions
def resize_to_height(img, height=64, max_width=1024):
    w, h = img.size
    new_w = max(1, round(w * height / h))
    new_w = min(new_w, max_width)
    return img.resize((new_w, height), Image.BILINEAR)


# random distortions for training
class Augment:
    def __init__(self, p=0.3, max_angle=5.0, max_shear=0.3):
        self.p = p
        self.max_angle = max_angle
        self.max_shear = max_shear

    def __call__(self, img):
        # fill corners with background colour
        fill = int(np.median(np.asarray(img)))

        if random.random() < self.p:
            s = random.uniform(-self.max_shear, self.max_shear)
            img = self._shear(img, s, fill)

        if random.random() < self.p:
            angle = random.uniform(-self.max_angle, self.max_angle)
            img = img.rotate(angle, resample=Image.BILINEAR, expand=True, fillcolor=fill)

        if random.random() < self.p:
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.6, 1.4))
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.8, 1.2))

        if random.random() < self.p * 0.5:
            radius = random.uniform(0.3, 1.0)
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))

        return img

    # slant, image widened to fit
    @staticmethod
    def _shear(img, s, fill=255):
        w, h = img.size
        new_w = w + int(abs(s) * h)

        if s < 0:
            c = s * h
        else:
            c = 0.0

        return img.transform((new_w, h), Image.AFFINE, (1, -s, c, 0, 1, 0),
                             resample=Image.BILINEAR, fillcolor=fill)


# one split: (image, ids, text)
class HandwritingDataset(Dataset):
    def __init__(self, csv_path, split, charset, image_root, height=64, max_width=1024,
                 augment=False):
        if isinstance(split, str):
            splits = {split}
        else:
            splits = set(split)

        rows = []
        with open(csv_path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r['split'] in splits:
                    rows.append(r)

        if not rows:
            raise ValueError(f"No records for split(s) {sorted(splits)} in {csv_path}")

        root = Path(image_root)
        self.paths = []
        self.texts = []
        self.widths = []

        for r in rows:
            if Path(r['image']).is_absolute():
                self.paths.append(Path(r['image']))
            else:
                self.paths.append(root/r['image'])

            self.texts.append(r['text'])

            # width after resize, from csv
            w = round(int(r['width']) * height / int(r['height']))
            self.widths.append(min(max_width, max(1, w)))

        # unknown characters fail here
        self.targets = []
        for t in self.texts:
            self.targets.append(charset.encode(t))

        self.charset = charset
        self.height = height
        self.max_width = max_width

        if augment:
            self.augment = Augment()
        else:
            self.augment = None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = load_image(self.paths[i])

        if self.augment is not None:
            img = self.augment(img)

        img = resize_to_height(img, self.height, self.max_width)

        # ink = 1, background = 0
        arr = 1.0 - np.asarray(img, dtype=np.float32) / 255.0
        image = torch.from_numpy(arr).unsqueeze(0)
        target = torch.tensor(self.targets[i], dtype=torch.long)

        return image, target, self.texts[i]


# batches of similar width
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
        batches = []

        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            self.epoch += 1
            rng.shuffle(idx)

            for start in range(0, len(idx), self.pool):
                pool = sorted(idx[start:start + self.pool], key=lambda i: self.widths[i])

                for i in range(0, len(pool), self.batch_size):
                    batches.append(pool[i:i + self.batch_size])

            rng.shuffle(batches)
        else:
            idx.sort(key=lambda i: self.widths[i])

            for i in range(0, len(idx), self.batch_size):
                batches.append(idx[i:i + self.batch_size])

        yield from batches

    def __len__(self):
        return (len(self.widths) + self.batch_size - 1) // self.batch_size


# pad images and labels in a batch
def collate_batch(batch, pad_to_multiple=32):
    images, targets, texts = zip(*batch)

    widths = []
    for im in images:
        widths.append(im.shape[-1])
    widths = torch.tensor(widths)

    max_w = int(widths.max())
    max_w = (max_w + pad_to_multiple - 1) // pad_to_multiple * pad_to_multiple
    height = images[0].shape[1]

    padded = torch.zeros(len(images), 1, height, max_w)
    for i, im in enumerate(images):
        padded[i, :, :, :im.shape[-1]] = im

    target_lengths = []
    for t in targets:
        target_lengths.append(len(t))
    target_lengths = torch.tensor(target_lengths)

    padded_targets = torch.zeros(len(targets), int(target_lengths.max()), dtype=torch.long)
    for i, t in enumerate(targets):
        padded_targets[i, :len(t)] = t

    # widths and lengths before padding
    return {
        "images": padded,
        "widths": widths,
        "targets": padded_targets,
        "target_lengths": target_lengths,
        "texts": list(texts),
    }


# train is shuffled, others not
def make_loader(csv_path, split, charset, image_root, batch_size=64, augment=False,
                num_workers=0, height=64, max_width=1024, pin_memory=False, seed=0):
    dataset = HandwritingDataset(csv_path, split, charset, image_root, height=height,
                                 max_width=max_width, augment=augment)

    shuffle = split == "train"
    sampler = BucketBatchSampler(dataset.widths, batch_size, shuffle=shuffle, seed=seed)

    return DataLoader(dataset, batch_sampler=sampler, num_workers=num_workers,
                      collate_fn=collate_batch, pin_memory=pin_memory,
                      persistent_workers=num_workers > 0)