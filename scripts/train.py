import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

# less GPU memory fragmentation, must be set before importing torch.
# Without it 6 GB fill up and training gets ~10x slower on Windows
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import numpy as np
import torch
import yaml
from torch import nn
from tqdm import tqdm

# needed to import from src
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import Charset, make_loader, resolve_image_root
from src.device import device_name, pick_device, synchronize
from src.evaluation import autocast, ctc_device_for, ctc_loss, evaluate, write_errors
from src.models import build_model, count_parameters

DATA = ROOT/"data"/"cyrillic_handwriting"
NUM_WORKERS = 4
HISTORY_FIELDS = ['epoch', 'train_loss', 'val_loss', 'val_cer', 'val_wer', 'val_acc',
                  'lr', 'train_img_per_s', 'seconds']

CONFIG_KEYS = {"model", "model_args", "height", "max_width", "batch_size", "epochs", "lr",
               "weight_decay", "warmup_epochs", "min_lr_ratio", "patience", "seed"}


# command-line options
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/crnn.yaml")
    p.add_argument("--seed", type=int, default=None, help="overrides the seed from the config")
    p.add_argument("--run-name", default=None, help="default: <config name>_s<seed>")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--epochs", type=int, default=None, help="overrides epochs (smoke tests)")
    p.add_argument("--max-train-batches", type=int, default=None, help="smoke tests")
    return p.parse_args()


# settings from the YAML config
def load_config(cli):
    path = ROOT/cli.config
    config = yaml.safe_load(path.read_text(encoding="utf-8"))

    missing = CONFIG_KEYS - set(config)
    unknown = set(config) - CONFIG_KEYS
    if missing or unknown:
        sys.exit(f"{path}: missing settings {sorted(missing)}, unknown settings {sorted(unknown)}")

    config['experiment'] = path.stem
    config['max_train_batches'] = cli.max_train_batches

    if cli.seed is not None:
        config['seed'] = cli.seed

    if cli.epochs is not None:
        config['epochs'] = cli.epochs

    return SimpleNamespace(**config)


# settings and run folder
def prepare_run(cli):
    if cli.resume:
        if not cli.run_name:
            sys.exit("--resume needs --run-name of the run to continue")

        run_dir = ROOT/"runs"/cli.run_name
        if not (run_dir/"last.pt").exists():
            sys.exit(f"Nothing to resume: {run_dir/'last.pt'} not found")

        # same settings as at the start
        settings = {"model_args": {}, "max_train_batches": None}
        settings.update(json.loads((run_dir/"config.json").read_text(encoding="utf-8")))
        return SimpleNamespace(**settings), run_dir

    args = load_config(cli)

    if cli.run_name:
        run_dir = ROOT/"runs"/cli.run_name
    else:
        run_dir = ROOT/"runs"/f"{args.experiment}_s{args.seed}"

    if (run_dir/"last.pt").exists():
        sys.exit(f"{run_dir} already contains a run. Use another --run-name or add --resume.")

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir/"config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    with open(run_dir/"history.csv", "w", newline="") as f:
        csv.writer(f).writerow(HISTORY_FIELDS)

    return args, run_dir


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# warmup, then cosine decay
def make_scheduler(optimizer, args, steps_per_epoch):
    total = args.epochs * steps_per_epoch
    warmup = max(1, int(args.warmup_epochs * steps_per_epoch))

    def factor(step):
        if step < warmup:
            return 0.01 + 0.99 * step / warmup

        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return (args.min_lr_ratio
                + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train_one_epoch(model, loader, optimizer, scheduler, criterion, device, ctc_device, scaler,
                    amp, max_batches=None):
    model.train()

    total_loss = 0.0
    n_batches = 0
    n_images = 0

    if max_batches:
        n_total = max_batches
    else:
        n_total = len(loader)

    start = time.perf_counter()
    bar = tqdm(loader, total=n_total, desc="train", leave=False)

    for i, batch in enumerate(bar):
        if max_batches and i >= max_batches:
            break

        with autocast(device, amp):
            logits = model(batch['images'].to(device, non_blocking=True))
        loss = ctc_loss(logits, batch, model, criterion, ctc_device)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()
        n_batches += 1
        n_images += len(batch['texts'])
        bar.set_postfix(loss=f"{total_loss / n_batches:.3f}")

    synchronize(device)
    seconds = time.perf_counter() - start

    return total_loss / max(n_batches, 1), n_images / seconds


# last.pt also stores training state
def save_checkpoint(path, model, charset, args, epoch, metrics, training_state=None):
    state = {
        "model_name": args.model,
        "model": model.state_dict(),
        "charset": charset.chars,
        "config": vars(args),
        "epoch": epoch,
        "val_metrics": metrics,
    }

    if training_state:
        state.update(training_state)

    torch.save(state, path)


# continue an interrupted run
def restore_training(run_dir, model, optimizer, scheduler, scaler, train_loader, device):
    state = torch.load(run_dir/"last.pt", map_location=device, weights_only=False)

    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    scaler.load_state_dict(state['scaler'])

    random.setstate(state['rng']['python'])
    np.random.set_state(state['rng']['numpy'])
    torch.set_rng_state(state['rng']['torch'].cpu())
    train_loader.batch_sampler.epoch = state['epoch']

    # drop rows of the unsaved epoch
    history_path = run_dir/"history.csv"

    rows = []
    with open(history_path, newline="") as f:
        for r in csv.DictReader(f):
            if int(r['epoch']) <= state['epoch']:
                rows.append(r)

    with open(history_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Resumed after epoch {state['epoch']} (best val CER so far {state['best_cer']:.4f})")

    return state['epoch'] + 1, state['best_cer'], state['bad_epochs']


# best.pt on all splits
def final_evaluation(run_dir, model, charset, criterion, args, device, amp, loader_kw, image_root):
    print("\nEvaluating the best model...")

    state = torch.load(run_dir/"best.pt", map_location=device, weights_only=False)
    model.load_state_dict(state['model'])

    epoch_seconds = []
    with open(run_dir/"history.csv", newline="") as f:
        for r in csv.DictReader(f):
            epoch_seconds.append(float(r['seconds']))

    results = {
        "experiment": args.experiment,
        "seed": args.seed,
        "model": args.model,
        "best_epoch": state['epoch'],
        "epochs_trained": len(epoch_seconds),
        "parameters": count_parameters(model),
        "device": device_name(device),
        "mixed_precision": amp,
        "train_hours": round(sum(epoch_seconds) / 3600, 2),
        "mean_epoch_seconds": round(sum(epoch_seconds) / max(len(epoch_seconds), 1), 1),
    }

    for split in ['val', 'test_in', 'test_out']:
        loader = make_loader(DATA/"splits.csv", split, charset, image_root, **loader_kw)
        metrics, preds, refs = evaluate(model, loader, charset, criterion, device, amp)
        results[split] = metrics
        write_errors(run_dir/f"errors_{split}.txt", preds, refs)

        print(f"  {split:9s} CER {metrics['cer']:.4f} (norm {metrics['cer_norm']:.4f}) "
              f"| WER {metrics['wer']:.4f} | acc {metrics['acc']:.4f}")

    (run_dir/"results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results to {run_dir}")


def train(args, run_dir, resume):
    set_seed(args.seed)

    # cuda > mps > cpu
    device = pick_device()
    ctc_device = ctc_device_for(device)
    amp = device.type == "cuda"

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    print(f"Run: {run_dir}")
    print(f"Device: {device_name(device)} (CTC loss on {ctc_device}), mixed precision: {amp}")

    # data
    image_root = resolve_image_root()
    charset = Charset.from_file(DATA/"charset.txt")

    loader_kw = dict(batch_size=args.batch_size, num_workers=NUM_WORKERS, height=args.height,
                     max_width=args.max_width, pin_memory=device.type == "cuda")
    train_loader = make_loader(DATA/"splits.csv", "train", charset, image_root,
                               augment=True, seed=args.seed, **loader_kw)
    val_loader = make_loader(DATA/"splits.csv", "val", charset, image_root, **loader_kw)

    print(f"Images: {image_root}")
    print(f"Train: {len(train_loader.dataset)} images, val: {len(val_loader.dataset)} images")

    # model, loss, optimizer, lr schedule
    model = build_model(args.model, len(charset), height=args.height, **args.model_args).to(device)

    print(f"Model: {args.model} {args.model_args}, {count_parameters(model) / 1e6:.2f}M parameters")

    # skip labels too long for image
    criterion = nn.CTCLoss(blank=Charset.BLANK, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    if args.max_train_batches:
        steps_per_epoch = min(len(train_loader), args.max_train_batches)
    else:
        steps_per_epoch = len(train_loader)

    scheduler = make_scheduler(optimizer, args, steps_per_epoch)

    start_epoch = 1
    best_cer = float("inf")
    bad_epochs = 0

    if resume:
        start_epoch, best_cer, bad_epochs = restore_training(
            run_dir, model, optimizer, scheduler, scaler, train_loader, device)

        if bad_epochs >= args.patience or start_epoch > args.epochs:
            print("This run had already finished training; only the final evaluation will run.")
            start_epoch = args.epochs + 1

    # training loop
    for epoch in range(start_epoch, args.epochs + 1):
        start = time.time()

        train_loss, train_speed = train_one_epoch(model, train_loader, optimizer, scheduler,
                                                  criterion, device, ctc_device, scaler, amp,
                                                  args.max_train_batches)
        val, _, _ = evaluate(model, val_loader, charset, criterion, device, amp)

        lr = optimizer.param_groups[0]['lr']
        seconds = time.time() - start

        with open(run_dir/"history.csv", "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{train_loss:.4f}", f"{val['loss']:.4f}",
                                    f"{val['cer']:.4f}", f"{val['wer']:.4f}", f"{val['acc']:.4f}",
                                    f"{lr:.2e}", f"{train_speed:.0f}", f"{seconds:.0f}"])

        improved = val['cer'] < best_cer
        if improved:
            mark = "  *best*"
        else:
            mark = ""

        print(f"Epoch {epoch:3d} | train loss {train_loss:.3f} | val loss {val['loss']:.3f} "
              f"| CER {val['cer']:.4f} | WER {val['wer']:.4f} | acc {val['acc']:.4f} "
              f"| lr {lr:.1e} | {train_speed:.0f} img/s | {seconds:.0f}s{mark}")

        # save best.pt if CER improved
        if improved:
            best_cer = val['cer']
            bad_epochs = 0
            save_checkpoint(run_dir/"best.pt", model, charset, args, epoch, val)
        else:
            bad_epochs += 1

        training_state = {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_cer": best_cer,
            "bad_epochs": bad_epochs,
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
            },
        }
        save_checkpoint(run_dir/"last.pt", model, charset, args, epoch, val, training_state)

        # early stopping
        if bad_epochs >= args.patience:
            print(f"Early stopping: no improvement for {args.patience} epochs")
            break

    final_evaluation(run_dir, model, charset, criterion, args, device, amp, loader_kw, image_root)


def main():
    cli = parse_args()
    args, run_dir = prepare_run(cli)

    try:
        train(args, run_dir, cli.resume)
    except KeyboardInterrupt:
        # last finished epoch is in last.pt
        print(f"\n\nInterrupted. Continue with:\n"
              f"    python scripts/train.py --run-name {run_dir.name} --resume")
        sys.exit(130)


if __name__ == "__main__":
    main()