import csv
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "cyrillic_handwriting"
VAL_FRAC = 0.10
TEST_FRAC = 0.10
SEED = 42
OUT_FIELDS = ["image", "text", "split", "dataset", "group", "width", "height"]


def pick_groups(sizes, candidates, target):
    # Takes whole groups until their total is close to target (within ±10%)
    chosen, total = [], 0
    for g in candidates:
        if total >= target * 0.9:
            break
        if total + sizes[g] <= target * 1.1:
            chosen.append(g)
            total += sizes[g]
    return chosen, total


def main():
    with open(DATA_DIR / "clean.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    report = []
    def log(msg=""):
        print(msg)
        report.append(msg)

    log(f"Loaded {len(rows)} records from clean.csv")

    #change ё -> е everywhere
    changed = []
    for r in rows:
        new = r["text"].replace("ё", "е").replace("Ё", "Е")
        if new != r["text"]:
            changed.append((Path(r["image"]).name, r["text"], new))
        r["text"] = new
    log(f"Replaced ё -> е in {len(changed)} records, for example:")
    for name, old, new in changed[:10]:
        log(f"      {name}: {old!r} -> {new!r}")

    # Split the original train into train / val / test_in by
    train_rows = [r for r in rows if r["split"] == "train"]
    sizes = Counter(r["group"] for r in train_rows)
    n_train = len(train_rows)
    val_target = int(n_train * VAL_FRAC)
    test_target = int(n_train * TEST_FRAC)

    # Very large groups always stay in train
    max_size = min(val_target, test_target) * 0.5
    candidates = [g for g in sizes if sizes[g] <= max_size]
    random.Random(SEED).shuffle(candidates)

    val_groups, val_n = pick_groups(sizes, candidates, val_target)
    rest = [g for g in candidates if g not in val_groups]
    test_groups, test_n = pick_groups(sizes, rest, test_target)

    assignment = {g: "val" for g in val_groups}
    assignment.update({g: "test_in" for g in test_groups})
    for r in rows:
        if r["split"] == "test":
            r["split"] = "test_out"
        else:
            r["split"] = assignment.get(r["group"], "train")

    counts = Counter(r["split"] for r in rows)
    log("\nSplit sizes:")
    for s in ("train", "val", "test_in", "test_out"):
        share = f"{counts[s] / n_train:.1%} of original train" if s != "test_out" else "original test"
        log(f"  {s:9s} {counts[s]:6d}  ({share})")

    log("\nGroups per split:")
    for s in ("val", "test_in"):
        gs = val_groups if s == "val" else test_groups
        log(f"  {s}: " + ", ".join(f"{g}({sizes[g]})" for g in sorted(gs, key=lambda g: -sizes[g])))
    train_groups = [g for g in sizes if g not in assignment]
    log(f"  train: {len(train_groups)} groups, the largest: "
        + ", ".join(f"{g}({sizes[g]})" for g in sorted(train_groups, key=lambda g: -sizes[g])[:6]))

    # 3. Character set
    charset = sorted(set("".join(r["text"] for r in rows)))
    train_chars = set("".join(r["text"] for r in rows if r["split"] == "train"))
    log(f"\nCharacter set: {len(charset)} characters")
    log(repr("".join(charset)))
    for s in ("val", "test_in", "test_out"):
        missing = set("".join(r["text"] for r in rows if r["split"] == s)) - train_chars
        log(f"Characters in {s} but not in train: {sorted(missing) if missing else 'none'}")

    # 4. Save
    with open(DATA_DIR / "splits.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUT_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (DATA_DIR / "charset.txt").write_text("".join(charset), encoding="utf-8")
    (DATA_DIR / "splits_report.txt").write_text("\n".join(report), encoding="utf-8")
    print(f"\nSaved: {DATA_DIR / 'splits.csv'}, {DATA_DIR / 'charset.txt'}, {DATA_DIR / 'splits_report.txt'}")


if __name__ == "__main__":
    main()