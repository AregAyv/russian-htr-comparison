import json
import random
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import Charset, load_image, make_loader, resolve_image_root
from src.device import pick_device
from src.evaluation import evaluate, load_checkpoint
from src.metrics import error_analysis, LENGTH_GROUPS

DATA = ROOT/"data"/"cyrillic_handwriting"
RUNS = ROOT/"runs"
OUT = ROOT/"reports"/"thesis"
SPLIT = 'test_in'   # tables of error types, lengths, confusions and examples
N_EXAMPLES = 10

# experiments in the order of the tables; first seed is used for examples
EXPERIMENTS = ['crnn', 'transformer_tuned', 'transformer', 'cnn']
NAMES = {'crnn': "CRNN", 'transformer_tuned': "Transformer (tuned)",
         'transformer': "Transformer", 'cnn': "CNN"}

# same colours as summarize.py (experiments sorted by name)
PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
COLORS = {'cnn': PALETTE[0], 'crnn': PALETTE[1], 'transformer': PALETTE[2],
          'transformer_tuned': PALETTE[3]}
ERROR_COLORS = {'sub': PALETTE[6], 'del': PALETTE[5], 'ins': PALETTE[7]}
TEXT = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"


# {experiment: [eval_best.json of every seed]}
def load_results():
    results = {}

    for exp in EXPERIMENTS:
        results[exp] = []

        for run_dir in sorted(RUNS.glob(f"{exp}_s*")):
            path = run_dir/"eval_best.json"
            if path.exists():
                r = json.loads(path.read_text(encoding="utf-8"))
                r['run'] = run_dir.name
                results[exp].append(r)

    return results


def mean_std(values):
    if len(values) > 1:
        return statistics.mean(values), statistics.stdev(values)
    else:
        return values[0], None


# 0.1177, 0.0016 -> '11.77 ± 0.16'
def pct(mean, std):
    if std is None:
        return f"{mean * 100:.2f}"
    else:
        return f"{mean * 100:.2f} ± {std * 100:.2f}"


def main_table(results):
    lines = ["| Model | Seeds | Params | CER val | CER test_in | CER test_out | "
             "WER test_in | Acc test_in | img/s |",
             "|---|---|---|---|---|---|---|---|---|"]

    for exp in EXPERIMENTS:
        runs = results[exp]
        cells = [NAMES[exp], str(len(runs)), f"{runs[0]['parameters'] / 1e6:.2f}M"]

        for split, key in [('val', 'cer'), ('test_in', 'cer'), ('test_out', 'cer'),
                           ('test_in', 'wer'), ('test_in', 'acc')]:
            values = []
            for r in runs:
                values.append(r[split][key])
            cells.append(pct(*mean_std(values)))

        speeds = []
        for r in runs:
            speeds.append(r['test_in']['img_per_s'])
        cells.append(f"{statistics.mean(speeds):.0f}")

        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


# mean over seeds of one metric of SPLIT
def mean_metric(runs, key):
    values = []
    for r in runs:
        values.append(r[SPLIT][key])
    return statistics.mean(values)


def length_names():
    names = []
    for low, high in LENGTH_GROUPS:
        if high >= 1000:
            names.append(f"{low}+")
        else:
            names.append(f"{low}-{high}")
    return names


def style_axes(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)

    for side in ['left', 'bottom']:
        ax.spines[side].set_color(GRID)

    ax.tick_params(colors=MUTED)


# stacked bars: CER of every model split into substitutions, deletions, insertions
def plot_error_types(results, path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = range(len(EXPERIMENTS))

    bottom = [0.0] * len(EXPERIMENTS)
    for kind, label in [('sub', "substitutions"), ('del', "deletions"), ('ins', "insertions")]:
        heights = []
        for exp in EXPERIMENTS:
            heights.append(mean_metric(results[exp], f"{kind}_rate") * 100)

        ax.bar(x, heights, bottom=bottom, width=0.55, color=ERROR_COLORS[kind], label=label,
               edgecolor="white", linewidth=2)

        for i in range(len(EXPERIMENTS)):
            bottom[i] += heights[i]

    ax.set_xticks(list(x))
    ax.set_xticklabels([NAMES[e] for e in EXPERIMENTS], color=TEXT)
    style_axes(ax, f"Error types on {SPLIT}", "CER, %")
    ax.legend(frameon=False, labelcolor=TEXT, loc="upper left", bbox_to_anchor=(1.0, 1.0))

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# grouped bars: CER for short, medium and long labels
def plot_length(results, path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    names = length_names()
    width = 0.8 / len(EXPERIMENTS)

    for j, exp in enumerate(EXPERIMENTS):
        heights = []
        for name in names:
            heights.append(mean_metric(results[exp], f"cer_len_{name}") * 100)

        positions = []
        for i in range(len(names)):
            positions.append(i - 0.4 + width * (j + 0.5))

        ax.bar(positions, heights, width=width, color=COLORS[exp], label=NAMES[exp],
               edgecolor="white", linewidth=2)

    ax.set_xticks(list(range(len(names))))
    ax.set_xticklabels([f"{n} characters" for n in names], color=TEXT)
    style_axes(ax, f"CER by label length on {SPLIT}", "CER, %")
    ax.legend(frameon=False, labelcolor=TEXT, loc="upper left", bbox_to_anchor=(1.0, 1.0))

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# predictions of the first seed of every experiment on SPLIT, in loader order
def predict_all(results, device):
    charset = Charset.from_file(DATA/"charset.txt")
    criterion = nn.CTCLoss(blank=Charset.BLANK, zero_infinity=True)
    image_root = resolve_image_root()
    amp = device.type == "cuda"

    preds = {}
    for exp in EXPERIMENTS:
        run = results[exp][0]['run']
        print(f"   predicting with {run}...")
        model, model_charset, config, _ = load_checkpoint(RUNS/run/"best.pt", device)

        loader = make_loader(DATA/"splits.csv", SPLIT, model_charset, image_root, batch_size=64,
                             height=config.get("height", 64),
                             max_width=config.get("max_width", 1024))
        _, preds[exp], refs = evaluate(model, loader, model_charset, criterion, device, amp)

    # image paths in the same order as the predictions
    paths = []
    for batch in loader.batch_sampler:
        for i in batch:
            paths.append(loader.dataset.paths[i])

    return preds, refs, paths


def confusions_table(preds, refs, top=10):
    lines = []

    for exp in EXPERIMENTS:
        a = error_analysis(preds[exp], refs, top=top)

        pairs = []
        for pair, n in a['top_substitutions']:
            pairs.append(f"{pair} ({n})")

        lines.append(f"**{NAMES[exp]}**: " + ", ".join(pairs))
        lines.append("")

    return "\n".join(lines)


# images where the models disagree, with the prediction of every model
def plot_examples(preds, refs, paths, path):
    candidates = []
    for i in range(len(refs)):
        answers = set()
        for exp in EXPERIMENTS:
            answers.add(preds[exp][i])
        if len(answers) > 1:
            candidates.append(i)

    chosen = random.Random(0).sample(candidates, min(N_EXAMPLES, len(candidates)))

    fig, axes = plt.subplots(len(chosen), 2, figsize=(11, 1.25 * len(chosen)),
                             gridspec_kw={"width_ratios": [1, 1.3]})
    if len(chosen) == 1:
        axes = [axes]

    for row, i in zip(axes, chosen):
        with load_image(paths[i]) as img:
            row[0].imshow(img, cmap="gray")
        row[0].axis("off")

        lines = [f"true:  {refs[i]}"]
        for exp in EXPERIMENTS:
            if preds[exp][i] == refs[i]:
                mark = "✓"
            else:
                mark = "✗"

            text = preds[exp][i]
            if text == "":
                text = "—"  # empty prediction

            lines.append(f"{mark} {NAMES[exp]}:  {text}")

        row[1].text(0, 0.5, "\n".join(lines), va="center", fontsize=8.5, color=TEXT,
                    family="DejaVu Sans")
        row[1].axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = load_results()

    for exp in EXPERIMENTS:
        if not results[exp]:
            sys.exit(f"No eval_best.json for {exp}: run evaluate.py for its runs first")

    # tables from eval_best.json
    print("1. Tables and charts")
    report = ["# Results", "", "CER, WER and accuracy in %, mean ± std over seeds.", "",
              main_table(results), ""]

    plot_error_types(results, OUT/"error_types.png")
    plot_length(results, OUT/"cer_by_length.png")

    # predictions of every model on the same images
    print("2. Predictions")
    device = pick_device()
    preds, refs, paths = predict_all(results, device)

    report += [f"## Most frequent substitutions on {SPLIT} (true->predicted, count)", "",
               confusions_table(preds, refs)]
    (OUT/"results.md").write_text("\n".join(report), encoding="utf-8")

    plot_examples(preds, refs, paths, OUT/"examples.png")

    print(f"\nSaved to {OUT}: results.md, error_types.png, cer_by_length.png, examples.png")


if __name__ == "__main__":
    main()
