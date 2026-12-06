import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
REPORTS = ROOT / "reports"
SPLITS = ["val", "test_in", "test_out"]
EXCLUDE = ["smoke"]  # runs whose name contains any of these are skipped

# Categorical palette in fixed order: a run keeps its colour on every chart.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def load_run(run_dir):
    # Results of one run: eval_best.json (evaluate.py) if present, otherwise
    # results.json (train.py). None if the run has not finished yet
    for name in ("eval_best.json", "results.json"):
        path = run_dir / name
        if path.exists():
            results = json.loads(path.read_text(encoding="utf-8"))
            results["_source"] = name
            break
    else:
        return None
    history = []
    if (run_dir / "history.csv").exists():
        with open(run_dir / "history.csv", newline="") as f:
            history = list(csv.DictReader(f))
    config_path = run_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    return {"name": run_dir.name, "results": results, "history": history, "config": config}


def summary_row(run):
    r, h, c = run["results"], run["history"], run["config"]
    seconds = [float(x["seconds"]) for x in h if x.get("seconds")]
    row = {
        "run": run["name"],
        # runs of one experiment differ only by seed: crnn_s42, crnn_s43 -> crnn
        "experiment": r.get("experiment") or c.get("experiment") or re.sub(r"_s\d+$", "", run["name"]),
        "model": r.get("model") or c.get("model", ""),
        "params_M": round(r.get("parameters", 0) / 1e6, 2),
        "best_epoch": r.get("best_epoch", r.get("epoch", "")),
        "epochs": len(h),
        "train_hours": round(sum(seconds) / 3600, 2) if seconds else "",
        "epoch_seconds": round(sum(seconds) / len(seconds)) if seconds else "",
        "device": r.get("device", ""),
        "seed": c.get("seed", ""),
        "source": r["_source"],
    }
    for split in SPLITS:
        m = r.get(split, {})
        for key in ("cer", "cer_norm", "wer", "wer_norm", "acc"):
            value = m.get(key)
            row[f"{split}_{key}"] = round(value, 4) if value is not None else ""
    row["img_per_s"] = round(r.get("test_out", {}).get("img_per_s", 0)) or ""
    return row


def style_axes(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel("epoch", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)


def zoom_top(series, skip=1):
    # Upper y-limit without the first epoch, whose huge values squeeze the plot
    tail = [v for values in series for v in values[skip:]]
    return max(tail) * 1.15 if tail else None


GROUP_METRICS = ["val_cer", "test_in_cer", "test_out_cer", "test_out_cer_norm",
                 "val_wer", "test_in_wer", "test_out_wer", "epochs", "train_hours", "img_per_s"]


def group_rows(rows):
    # Mean and std over the seeds of each experiment (std is empty for one seed)
    groups = defaultdict(list)
    for r in rows:
        groups[r["experiment"]].append(r)
    out = []
    for name, members in groups.items():
        g = {"experiment": name, "model": members[0]["model"], "params_M": members[0]["params_M"],
             "n_seeds": len(members), "seeds": " ".join(str(m["seed"]) for m in members)}
        for key in GROUP_METRICS:
            values = [float(m[key]) for m in members if m.get(key) not in ("", None)]
            g[f"{key}_mean"] = round(statistics.mean(values), 4) if values else ""
            g[f"{key}_std"] = round(statistics.stdev(values), 4) if len(values) > 1 else ""
        out.append(g)
    return out


def fmt(mean, std, pct=True):
    # '12.79 ± 0.21' in percent, or just the mean when there is no spread
    if mean == "":
        return "-"
    k = 100 if pct else 1
    return f"{mean * k:.2f}" + (f" ± {std * k:.2f}" if std != "" else "")


def plot_cer(runs, path):
    # Validation CER per epoch; all seeds of one experiment share a colour
    fig, ax = plt.subplots(figsize=(8, 4.5))
    experiments = list(dict.fromkeys(r["experiment"] for r in runs))
    labelled = set()
    for run in runs:
        h = run["history"]
        if not h:
            continue
        exp = run["experiment"]
        ax.plot([int(x["epoch"]) for x in h], [float(x["val_cer"]) for x in h],
                color=PALETTE[experiments.index(exp) % len(PALETTE)], linewidth=2,
                label=None if exp in labelled else exp)
        labelled.add(exp)
    style_axes(ax, "Validation CER per epoch (epoch 1 cropped)", "CER")
    ax.set_ylim(0, zoom_top([[float(x["val_cer"]) for x in r["history"]] for r in runs]))
    if len(experiments) > 1:
        ax.legend(frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_loss(runs, path):
    # One panel per run: train vs validation loss
    runs = [r for r in runs if r["history"]]
    if not runs:
        return
    cols = min(3, len(runs))
    rows = math.ceil(len(runs) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 3.5 * rows), squeeze=False, sharey=True)
    for ax, run in zip(axes.flat, runs):
        h = run["history"]
        epochs = [int(x["epoch"]) for x in h]
        ax.plot(epochs, [float(x["train_loss"]) for x in h], color=PALETTE[0], linewidth=2, label="train")
        ax.plot(epochs, [float(x["val_loss"]) for x in h], color=PALETTE[1], linewidth=2, label="val")
        style_axes(ax, run["name"], "CTC loss")
        ax.legend(frameon=False, labelcolor=TEXT)
    top = zoom_top([[float(x[k]) for x in r["history"]] for r in runs for k in ("train_loss", "val_loss")])
    axes.flat[0].set_ylim(0, top)  # shared y-axis: applies to every panel
    for ax in list(axes.flat)[len(runs):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    # Load every finished run in runs/, except the excluded ones
    dirs = sorted(p for p in RUNS.iterdir() if p.is_dir())
    dirs = [d for d in dirs if not any(x in d.name for x in EXCLUDE)]
    runs = [r for r in (load_run(d) for d in dirs) if r is not None]
    if not runs:
        raise SystemExit(f"No finished runs found in {RUNS}")

    # Table 1: one row per run -> reports/summary.csv
    REPORTS.mkdir(exist_ok=True)
    rows = [summary_row(r) for r in runs]
    for run, row in zip(runs, rows):
        run["experiment"] = row["experiment"]
    with open(REPORTS / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'run':24s} {'model':8s} {'params':>7s} {'epochs':>6s} {'hours':>6s} "
          f"{'val CER':>8s} {'test_in':>8s} {'test_out':>8s} {'out norm':>8s} {'img/s':>6s}")
    for r in rows:
        print(f"{r['run']:24s} {r['model']:8s} {r['params_M']:>6}M {r['epochs']:>6} {str(r['train_hours']):>6s} "
              f"{str(r['val_cer']):>8s} {str(r['test_in_cer']):>8s} {str(r['test_out_cer']):>8s} "
              f"{str(r['test_out_cer_norm']):>8s} {str(r['img_per_s']):>6s}")

    # Table 2: one row per experiment, mean ± std over seeds -> reports/summary_grouped.csv
    groups = group_rows(rows)
    with open(REPORTS / "summary_grouped.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(groups[0]))
        w.writeheader()
        w.writerows(groups)
    print(f"\nPer experiment, CER in %, mean ± std over seeds:")
    print(f"{'experiment':20s} {'seeds':>5s} {'val':>14s} {'test_in':>14s} {'test_out':>14s}")
    for g in groups:
        print(f"{g['experiment']:20s} {g['n_seeds']:>5d} {fmt(g['val_cer_mean'], g['val_cer_std']):>14s} "
              f"{fmt(g['test_in_cer_mean'], g['test_in_cer_std']):>14s} "
              f"{fmt(g['test_out_cer_mean'], g['test_out_cer_std']):>14s}")

    # Training curves -> reports/curves_cer.png, curves_loss.png
    plot_cer(runs, REPORTS / "curves_cer.png")
    plot_loss(runs, REPORTS / "curves_loss.png")
    print(f"\nSaved {REPORTS / 'summary.csv'}, summary_grouped.csv, curves_cer.png, curves_loss.png")


if __name__ == "__main__":
    main()