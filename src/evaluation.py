"""
Code shared by training and evaluation, so that both measure models identically.

    autocast                                  mixed precision context (CUDA only)
    ctc_loss                                  CTC loss in float32
    greedy_decode                             model output -> text
    evaluate                                  metrics, predictions and model speed on a loader
    load_checkpoint                           model + charset from a .pt file
    write_errors                              examples of wrong predictions to a text file
"""
import time

import torch

from src.data import Charset
from src.device import synchronize
from src.metrics import all_metrics
from src.models import build_model


def autocast(device, enabled):
    """Mixed precision: most layers run in float16, which is up to ~2x faster on
    NVIDIA tensor cores (RTX 20xx and newer). Only used on CUDA."""
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)


def ctc_device_for(device):
    """CTC may not be implemented for Apple MPS, so there it runs on the CPU."""
    return torch.device("cpu") if device.type == "mps" else device


def ctc_loss(logits, batch, model, criterion, ctc_device):
    """CTC loss. Always computed in float32: CTC sums many small probabilities
    and is numerically unstable in float16. Gradients flow back to the model
    even when the loss itself is computed on the CPU."""
    log_probs = logits.float().log_softmax(2).permute(1, 0, 2)   # (T, B, C) as CTCLoss expects
    input_lengths = model.output_lengths(batch["widths"])
    return criterion(log_probs.to(ctc_device), batch["targets"].to(ctc_device),
                     input_lengths.to(ctc_device), batch["target_lengths"].to(ctc_device))


def greedy_decode(logits, lengths, charset):
    ids = logits.argmax(2).cpu()
    return [charset.ctc_decode(ids[i, : int(lengths[i])].tolist()) for i in range(ids.shape[0])]


@torch.no_grad()
def evaluate(model, loader, charset, criterion, device, amp=False):
    """Returns metrics, predictions and references. metrics['img_per_s'] is the
    speed of the model itself (forward pass only, without data loading)."""
    ctc_device = ctc_device_for(device)
    model.eval()
    preds, refs, total_loss, model_time = [], [], 0.0, 0.0
    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        synchronize(device)
        start = time.perf_counter()
        with autocast(device, amp):
            logits = model(images)
        synchronize(device)
        model_time += time.perf_counter() - start
        loss = ctc_loss(logits, batch, model, criterion, ctc_device)
        total_loss += loss.item() * len(batch["texts"])
        preds += greedy_decode(logits, model.output_lengths(batch["widths"]), charset)
        refs += batch["texts"]
    metrics = all_metrics(preds, refs)
    metrics["loss"] = total_loss / len(refs)
    metrics["img_per_s"] = len(refs) / max(model_time, 1e-9)
    return metrics, preds, refs


def load_checkpoint(path, device):
    """Rebuilds the model saved in best.pt / last.pt. The charset is taken from
    the checkpoint itself, so the model always decodes with its own alphabet."""
    state = torch.load(path, map_location=device, weights_only=False)
    config = state["config"]
    charset = Charset(state["charset"])
    model = build_model(state["model_name"], len(charset), height=config.get("height", 64),
                        **config.get("model_args", {})).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, charset, config, state


def write_errors(path, preds, refs, limit=200):
    with open(path, "w", encoding="utf-8") as f:
        for p, r in [(p, r) for p, r in zip(preds, refs) if p != r][:limit]:
            f.write(f"ref:  {r}\npred: {p}\n\n")