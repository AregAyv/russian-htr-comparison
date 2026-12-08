import csv
import re
import sys
from collections import Counter
from pathlib import Path

from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import resolve_image_root

DATASET_NAME = "cyrillic_handwriting"
OUT_DIR = ROOT/"data"/DATASET_NAME
VERIFY_IMAGES = True

RUSSIAN_LOWER = "абвгдежзийклмнопрстуфхцчшщъыьэюя"
RUSSIAN = set(RUSSIAN_LOWER + RUSSIAN_LOWER.upper())
DIGITS = set("0123456789")
COMMON_PUNCT = set(".,-:;()\"'!?%/ ")


def read_tsv(path):
    rows = []

    with open(path, encoding="utf-8", newline="") as f:
        for line in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if line:
                rows.append((line[0].strip(), "\t".join(line[1:])))

    return rows


#get group name of file
def group_of(fname):
    m = re.match(r"[A-Za-z]+", Path(fname).stem)

    if m:
        return m.group(0).lower()
    else:
        return "unknown"


#Set flangs for what to change later
def flags_for(text):
    chars = set(text)

    latin = set()
    for c in chars:
        if "a" <= c.lower() <= "z":
            latin.add(c)

    flags = []

    if "ё" in chars or "Ё" in chars:
        flags.append("yo")

    if latin:
        flags.append("latin")

    known = RUSSIAN | {"ё", "Ё"} | DIGITS | COMMON_PUNCT

    # characters of the label that are not known and not Latin 
    if chars - known - latin:
        flags.append("rare_symbol")

    return ";".join(flags)


def main():
    src = resolve_image_root()
    out = OUT_DIR
    out.mkdir(parents=True, exist_ok=True)

    report = []

    def log(msg=""):
        print(msg)
        report.append(msg)

    log(f"Source: {src}")

    records = []
    removed = {"empty label": [], "missing file": [], "broken image": []}
    modes = Counter()

    for split in ['train', 'test']:
        rows = read_tsv(src/f"{split}.tsv")
        log(f"{split}.tsv: {len(rows)} records")

        for fname, raw in tqdm(rows, desc=split):
            text = re.sub(r"\s+", " ", raw).strip()
            img_path = src/split/fname

            if not text:
                removed['empty label'].append((fname, raw))
                continue

            if not img_path.exists():
                removed['missing file'].append((fname, raw))
                continue

            try:
                if VERIFY_IMAGES:
                    with Image.open(img_path) as im:
                        im.verify()

                with Image.open(img_path) as im:
                    width = im.width
                    height = im.height
                    mode = im.mode
            except Exception:
                removed['broken image'].append((fname, raw))
                continue

            modes[mode] += 1

            if split == "train":
                group = group_of(fname)
            else:
                group = "test"

            records.append({
                "image": f"{split}/{fname}",
                "text": text,
                "split": split,
                "dataset": DATASET_NAME,
                "group": group,
                "width": width,
                "height": height,
                "mode": mode,
                "flags": flags_for(text),
            })

    #Make report
    log("\nRemoved records:")
    for reason, items in removed.items():
        log(f"  {reason}: {len(items)}")

        for fname, t in items[:10]:
            log(f"      {fname}: {t!r}")

    n_train = 0
    n_test = 0
    for r in records:
        if r['split'] == "train":
            n_train += 1
        else:
            n_test += 1

    log(f"\nRemaining: {len(records)} (train {n_train}, test {n_test})")
    log(f"Color modes: {dict(modes)}")

    log("\nFlagged records (kept, to be decided when merging):")
    for flag in ['yo', 'latin', 'rare_symbol']:
        items = []
        for r in records:
            if flag in r['flags'].split(";"):
                items.append(r)

        log(f"  {flag}: {len(items)}")

        for r in items[:8]:
            log(f"      {Path(r['image']).name}: {r['text']!r}")

    groups = Counter()
    for r in records:
        if r['split'] == "train":
            groups[r['group']] += 1

    log(f"\nGroups (prefixes) in train: {len(groups)}")
    for g, n in groups.most_common():
        log(f"    {g}: {n}")

    train_chars = set()
    test_chars = set()
    for r in records:
        if r['split'] == "train":
            train_chars |= set(r['text'])
        else:
            test_chars |= set(r['text'])

    test_only = test_chars - train_chars
    if test_only:
        log(f"\nCharacters found only in test: {sorted(test_only)}")
    else:
        log("\nCharacters found only in test: none")

    fields = ['image', 'text', 'split', 'dataset', 'group', 'width', 'height', 'mode', 'flags']

    with open(out/"clean.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)

    (out/"clean_report.txt").write_text("\n".join(report), encoding="utf-8")
    print(f"\nDone: {out/'clean.csv'}, report: {out/'clean_report.txt'}")


if __name__ == "__main__":
    main()