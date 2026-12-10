import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/"runs"
REPORTS = ROOT/"reports"
SPLITS = ['val', 'test_in', 'test_out']
EXCLUDE = ['smoke']  # skip runs with these names

# chart colours
PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
TEXT = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"

GROUP_METRICS = ['val_cer', 'test_in_cer', 'test_out_cer', 'test_out_cer_norm',
                 'val_wer', 'test_in_wer', 'test_out_wer', 'epochs', 'train_hours', 'img_per_s']


def load_run(run_dir):
    # None if the run is not finished
    results = None
    for name in ['eval_best.json', 'results.json']:
        path = run_dir/name
        if path.exists():
            results = json.loads(path.read_text(encoding="utf-8"))
            results['_source'] = name
            break

    if results is None:
        return None

    history = []
    if (run_dir/"history.csv").exists():
        with open(run_dir/"history.csv", newline="") as f:
            history = list(csv.DictReader(f))

    config = {}
    if (run_dir/"config.json").exists():
        config = json.loads((run_dir/"config.json").read_text(encoding="utf-8"))

    return {"name": run_dir.name, "results": results, "history": history, "config": config}


def summary_row(run):
    r = run['results']
    h = run['history']
    c = run['config']

    seconds = []
    for x in h:
        if x.get("seconds"):
            seconds.append(float(x['seconds']))

    # crnn_s42 -> crnn
    experiment = r.get("experiment")
    if not experiment:
        experiment = c.get("experiment")
    if not experiment:
        experiment = re.sub(r"_s\d+$", "", run['name'])

    model = r.get("model")
    if not model:
        model = c.get("model", "")

    # fastest epoch: slowdowns only add time
    if seconds:
        fastest = min(seconds)
        epoch_seconds = round(fastest)
        train_hours = round(fastest * len(seconds) / 3600, 2)
    else:
        train_hours = ""
        epoch_seconds = ""

    row = {
        "run": run['name'],
        "experiment": experiment,
        "model": model,
        "params_M": round(r.get("parameters", 0) / 1e6, 2),
        "best_epoch": r.get("best_epoch", r.get("epoch", "")),
        "epochs": len(h),
        "train_hours": train_hours,
        "epoch_seconds": epoch_seconds,
        "device": r.get("device", ""),
        "seed": c.get("seed", ""),
        "source": r['_source'],
    }

    for split in SPLITS:
        m = r.get(split, {})

        for key in ['cer', 'cer_norm', 'wer', 'wer_norm', 'acc']:
            value = m.get(key)
            if value is None:
                row[f"{split}_{key}"] = ""
            else:
                row[f"{split}_{key}"] = round(value, 4)

    # speed on test_in: same images for every model
    speed = round(r.get("test_in", {}).get("img_per_s", 0))
    if speed:
        row['img_per_s'] = speed
    else:
        row['img_per_s'] = ""

    return row


def style_axes(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel("epoch", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)

    for side in ['left', 'bottom']:
        ax.spines[side].set_color(GRID)

    ax.tick_params(colors=MUTED)


def zoom_top(series, skip=1):
    # y-limit without the huge first epoch
    tail = []
    for values in series:
        tail.extend(values[skip:])

    if tail:
        return max(tail) * 1.15
    else:
        return None


def group_rows(rows):
    # mean and std over seeds
    groups = defaultdict(list)
    for r in rows:
        groups[r['experiment']].append(r)

    out = []
    for name, members in groups.items():
        seeds = []
        for m in members:
            seeds.append(str(m['seed']))

        g = {
            "experiment": name,
            "model": members[0]['model'],
            "params_M": members[0]['params_M'],
            "n_seeds": len(members),
            "seeds": " ".join(seeds),
        }

        for key in GROUP_METRICS:
            values = []
            for m in members:
                if m.get(key) not in ("", None):
                    values.append(float(m[key]))

            if values:
                g[f"{key}_mean"] = round(statistics.mean(values), 4)
            else:
                g[f"{key}_mean"] = ""

            if len(values) > 1:
                g[f"{key}_std"] = round(statistics.stdev(values), 4)
            else:
                g[f"{key}_std"] = ""

        out.append(g)

    return out


def fmt(mean, std, pct=True):
    # 0.1279, 0.0021 -> '12.79 ± 0.21'
    if mean == "":
        return "-"

    if pct:
        k = 100
    else:
        k = 1

    if std == "":
        return f"{mean * k:.2f}"
    else:
        return f"{mean * k:.2f} ± {std * k:.2f}"


def plot_cer(runs, path):
    # one colour per experiment
    fig, ax = plt.subplots(figsize=(8, 4.5))

    experiments = []
    for r in runs:
        if r['experiment'] not in experiments:
            experiments.append(r['experiment'])

    labelled = set()
    all_cer = []

    for run in runs:
        h = run['history']

        epochs = []
        cer = []
        for x in h:
            epochs.append(int(x['epoch']))
            cer.append(float(x['val_cer']))
        all_cer.append(cer)

        if not h:
            continue

        exp = run['experiment']
        color = PALETTE[experiments.index(exp) % len(PALETTE)]

        # one legend entry per experiment
        if exp in labelled:
            label = None
        else:
            label = exp

        ax.plot(epochs, cer, color=color, linewidth=2, label=label)
        labelled.add(exp)

    style_axes(ax, "Validation CER per epoch (epoch 1 cropped)", "CER")
    ax.set_ylim(0, zoom_top(all_cer))

    if len(experiments) > 1:
        ax.legend(frameon=False, labelcolor=TEXT)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_loss(runs, path):
    # one panel per run
    with_history = []
    for r in runs:
        if r['history']:
            with_history.append(r)
    runs = with_history

    if not runs:
        return

    cols = min(3, len(runs))
    rows = math.ceil(len(runs) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 3.5 * rows),
                             squeeze=False, sharey=True)

    all_losses = []

    for ax, run in zip(axes.flat, runs):
        epochs = []
        train_loss = []
        val_loss = []
        for x in run['history']:
            epochs.append(int(x['epoch']))
            train_loss.append(float(x['train_loss']))
            val_loss.append(float(x['val_loss']))

        all_losses.append(train_loss)
        all_losses.append(val_loss)

        ax.plot(epochs, train_loss, color=PALETTE[0], linewidth=2, label="train")
        ax.plot(epochs, val_loss, color=PALETTE[1], linewidth=2, label="val")
        style_axes(ax, run['name'], "CTC loss")
        ax.legend(frameon=False, labelcolor=TEXT)

    axes.flat[0].set_ylim(0, zoom_top(all_losses))  # applies to all panels

    # hide empty panels
    for ax in list(axes.flat)[len(runs):]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    # load finished runs
    runs = []
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir():
            continue

        excluded = False
        for x in EXCLUDE:
            if x in d.name:
                excluded = True

        if excluded:
            continue

        run = load_run(d)
        if run is not None:
            runs.append(run)

    if not runs:
        raise SystemExit(f"No finished runs found in {RUNS}")

    # table per run
    REPORTS.mkdir(exist_ok=True)

    rows = []
    for run in runs:
        row = summary_row(run)
        run['experiment'] = row['experiment']
        rows.append(row)

    with open(REPORTS/"summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'run':24s} {'model':8s} {'params':>7s} {'epochs':>6s} {'hours':>6s} "
          f"{'val CER':>8s} {'test_in':>8s} {'test_out':>8s} {'out norm':>8s} {'img/s':>6s}")

    for r in rows:
        print(f"{r['run']:24s} {r['model']:8s} {r['params_M']:>6}M {r['epochs']:>6} "
              f"{str(r['train_hours']):>6s} {str(r['val_cer']):>8s} {str(r['test_in_cer']):>8s} "
              f"{str(r['test_out_cer']):>8s} {str(r['test_out_cer_norm']):>8s} "
              f"{str(r['img_per_s']):>6s}")

    # table per experiment
    groups = group_rows(rows)

    with open(REPORTS/"summary_grouped.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(groups[0]))
        w.writeheader()
        w.writerows(groups)

    print(f"\nPer experiment, CER in %, mean ± std over seeds:")
    print(f"{'experiment':20s} {'seeds':>5s} {'val':>14s} {'test_in':>14s} {'test_out':>14s}")

    for g in groups:
        print(f"{g['experiment']:20s} {g['n_seeds']:>5d} "
              f"{fmt(g['val_cer_mean'], g['val_cer_std']):>14s} "
              f"{fmt(g['test_in_cer_mean'], g['test_in_cer_std']):>14s} "
              f"{fmt(g['test_out_cer_mean'], g['test_out_cer_std']):>14s}")

    # training curves
    plot_cer(runs, REPORTS/"curves_cer.png")
    plot_loss(runs, REPORTS/"curves_loss.png")

    print(f"\nSaved {REPORTS/'summary.csv'}, summary_grouped.csv, curves_cer.png, curves_loss.png")


if __name__ == "__main__":
    main()