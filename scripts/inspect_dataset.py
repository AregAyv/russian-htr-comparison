import csv
import random
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT/"reports"

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
ANNOT_EXT = {".csv", ".tsv", ".txt", ".json", ".jsonl"}
RUSSIAN = set("абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")
random.seed(42)


class Tee:
    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def get_root():
    if len(sys.argv) > 1:
        return Path(sys.argv[1]).expanduser().resolve()

    import kagglehub

    path = kagglehub.dataset_download("constantinwerner/cyrillic-handwriting-dataset")
    return Path(path)


def header(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)



def print_tree(root, max_depth=2, max_files=8):
    header(f"1. FOLDER STRUCTURE: {root}")

    def walk(p, depth):
        dirs = []
        files = []
        for c in sorted(p.iterdir()):
            if c.is_dir():
                dirs.append(c)
            elif c.is_file():
                files.append(c)

        indent = "    " * depth

        for d in dirs:
            n = 0
            for f in d.rglob("*"):
                if f.is_file():
                    n += 1

            print(f"{indent}{d.name}/  ({n} files inside)")

            if depth < max_depth:
                walk(d, depth + 1)

        for f in files[:max_files]:
            print(f"{indent}{f.name}  ({f.stat().st_size / 1024:.1f} KB)")

        if len(files) > max_files:
            print(f"{indent}... and {len(files) - max_files} more files")

    walk(root, 0)


def collect_images(root):
    header("2. IMAGES")

    images = []
    for p in root.rglob("*"):
        if p.suffix.lower() in IMAGE_EXT:
            images.append(p)

    by_ext = Counter()
    by_folder = Counter()
    for p in images:
        by_ext[p.suffix.lower()] += 1
        by_folder[str(p.parent.relative_to(root))] += 1

    print(f"Total images: {len(images)}")
    print("By extension:", dict(by_ext))

    print("By folder:")
    for folder, n in by_folder.most_common(15):
        print(f"    {folder}: {n}")

    return images


def image_stats(images, n=300):
    header(f"3. IMAGE SIZES (random sample of {min(n, len(images))})")

    if not images:
        print("No images found.")
        return

    from PIL import Image

    widths = []
    heights = []
    modes = Counter()

    for p in random.sample(images, min(n, len(images))):
        try:
            with Image.open(p) as im:
                widths.append(im.width)
                heights.append(im.height)
                modes[im.mode] += 1
        except Exception as e:
            print(f"    Failed to open: {p.name} ({e})")

    if not widths:
        return

    ratios = []
    for w, h in zip(widths, heights):
        ratios.append(w / h)

    def desc(xs):
        return f"min {min(xs):.0f}, median {statistics.median(xs):.0f}, max {max(xs):.0f}"

    print(f"Width:   {desc(widths)}")
    print(f"Height:  {desc(heights)}")
    print(f"Width/height: min {min(ratios):.2f}, median {statistics.median(ratios):.2f}, "
          f"max {max(ratios):.2f}")
    print("Color modes:", dict(modes))
    print("Hint: width/height > 3 usually means lines/words, around 0.7 means full pages.")



def find_annotations(root):
    files = []
    for p in root.rglob("*"):
        if p.suffix.lower() in ANNOT_EXT and p.is_file():
            files.append(p)

    return sorted(files, key=lambda p: p.stat().st_size, reverse=True)


def show_raw(path, n_lines=25):
    print(f"\n--- {path.name}  ({path.stat().st_size / 1024:.1f} KB), first {n_lines} lines ---")

    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i >= n_lines:
                break
            print(repr(line.rstrip("\n")))  # repr shows tabs and hidden characters


def parse_table(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        first = f.readline()

    if "\t" in first:
        sep = "\t"
    elif "," in first:
        sep = ","
    else:
        return None

    rows = []
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f, delimiter=sep, quoting=csv.QUOTE_NONE)
        for row in reader:
            if len(row) >= 2:
                rows.append(row)

    if not rows:
        return None

    ncols = len(rows[0])
    for r in rows:
        ncols = min(ncols, len(r))

    def img_share(col):
        count = 0
        for r in rows:
            if Path(r[col]).suffix.lower() in IMAGE_EXT:
                count += 1
        return count / len(rows)

    file_col = 0
    for col in range(1, ncols):
        if img_share(col) > img_share(file_col):
            file_col = col

    if img_share(file_col) < 0.5:
        return None

    if file_col == 0:
        text_col = 1
    else:
        text_col = 0

    if Path(rows[0][file_col]).suffix.lower() not in IMAGE_EXT:
        print(f"First row looks like a header: {rows[0]}")
        rows = rows[1:]

    pairs = []
    for r in rows:
        if text_col > file_col:
            text = sep.join(r[text_col:])
        else:
            text = r[text_col]
        pairs.append((r[file_col], text))

    return pairs


def char_category(ch):
    if ch in RUSSIAN:
        return "Russian letters"
    if ch.isdigit():
        return "digits"
    if ch == " ":
        return "space"
    if "LATIN" in unicodedata.name(ch, ""):
        return "Latin"
    if "CYRILLIC" in unicodedata.name(ch, ""):
        return "non-Russian Cyrillic (Kazakh etc.)"
    if unicodedata.category(ch).startswith("P"):
        return "punctuation"
    return "other"


def label_stats(pairs, name):
    header(f"5. LABEL STATISTICS: {name}")

    texts = []
    lengths = []
    words = []
    empty = 0
    for _, t in pairs:
        texts.append(t)
        lengths.append(len(t))
        words.append(len(t.split()))
        if not t.strip():
            empty += 1

    print(f"Records: {len(texts)}")
    print(f"Length in chars: min {min(lengths)}, median {statistics.median(lengths)}, "
          f"max {max(lengths)}")
    print(f"Words per record: min {min(words)}, median {statistics.median(words)}, "
          f"max {max(words)}")
    print(f"Empty labels: {empty}")
    print(f"Repeated labels: {len(texts) - len(set(texts))}")

    chars = Counter("".join(texts))
    print(f"\nUnique characters: {len(chars)}")

    groups = {}
    for ch, n in chars.items():
        groups.setdefault(char_category(ch), []).append((ch, n))

    for cat, items in sorted(groups.items()):
        items.sort(key=lambda x: -x[1])

        shown = []
        for c, n in items[:40]:
            shown.append(f"{c!r}:{n}")

        print(f"  {cat} ({len(items)}): {' '.join(shown)}")

    has_yo = chars.get("ё", 0) + chars.get("Ё", 0)
    has_e = chars.get("е", 0) + chars.get("Е", 0)
    print(f"\nLetter ё occurs {has_yo} times (е: {has_e} times)")

    upper = 0
    for c, n in chars.items():
        if c.isupper():
            upper += n
    print(f"Uppercase letters: {upper}")

    print("\nRandom label examples:")
    for f, t in random.sample(pairs, min(15, len(pairs))):
        print(f"    {f}  ->  {t!r}")


def check_files(pairs, images, annot_path):
    own_dir = annot_path.with_suffix("")

    if own_dir.is_dir():
        own_images = []
        for p in images:
            if own_dir in p.parents:
                own_images.append(p)
        images = own_images

    names = set()
    for p in images:
        names.add(p.name)

    missing = []
    labelled = set()
    for f, _ in pairs:
        labelled.add(Path(f).name)
        if Path(f).name not in names:
            missing.append(f)

    if missing:
        print(f"\nLabels without a matching image: {len(missing)} (e.g. {missing[:3]})")
    else:
        print(f"\nLabels without a matching image: {len(missing)}")

    if own_dir.is_dir():
        scope = own_dir.name + "/"
    else:
        scope = "all found images"
    print(f"Images without a label (in {scope}): {len(names - labelled)}")


def save_samples(pairs, images, out_path, n=12):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    by_name = {}
    for p in images:
        by_name[p.name] = p

    chosen = []
    if pairs:
        for f, t in pairs:
            if Path(f).name in by_name:
                chosen.append((by_name[Path(f).name], t))
    else:
        for p in images:
            chosen.append((p, ""))

    if not chosen:
        return

    chosen = random.sample(chosen, min(n, len(chosen)))

    fig, axes = plt.subplots(len(chosen), 1, figsize=(10, 1.6 * len(chosen)))
    if len(chosen) == 1:
        axes = [axes]

    for ax, (p, t) in zip(axes, chosen):
        with Image.open(p) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"{p.name}: {t}", fontsize=10, loc="left")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=100)
    plt.close(fig)
    print(f"\nSamples saved to {out_path}")


def main():
    root = get_root()
    name = root.name

    REPORTS.mkdir(exist_ok=True)
    sys.stdout = Tee(REPORTS/f"report_{name}.txt")

    print_tree(root)
    images = collect_images(root)
    image_stats(images)

    header("4. ANNOTATION FILES")
    annots = find_annotations(root)

    if not annots:
        print("No annotation files (csv/tsv/txt/json) found.")

    all_pairs = []
    for a in annots[:6]:
        show_raw(a)

        if a.suffix.lower() in {".csv", ".tsv", ".txt"}:
            pairs = parse_table(a)

            if pairs:
                label_stats(pairs, a.name)
                check_files(pairs, images, a)
                all_pairs.extend(pairs)

    save_samples(all_pairs, images, REPORTS/f"samples_{name}.png")
    print(f"\nReport saved to {REPORTS/f'report_{name}.txt'}")


if __name__ == "__main__":
    main()