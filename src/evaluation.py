import time

import torch

from src.data import Charset
from src.device import synchronize
from src.metrics import all_metrics
from src.models import build_model




# float16 on NVIDIA GPUs only
def autocast(device, enabled):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)


# CTC on CPU for Apple GPU
def ctc_device_for(device):
    if device.type == "mps":
        return torch.device("cpu")
    else:
        return device


# CTC loss
def ctc_loss(logits, batch, model, criterion, ctc_device):
    # (B, T, C) -> (T, B, C)
    log_probs = logits.float().log_softmax(2).permute(1, 0, 2)
    input_lengths = model.output_lengths(batch['widths'])

    return criterion(log_probs.to(ctc_device), batch['targets'].to(ctc_device),
                     input_lengths.to(ctc_device), batch['target_lengths'].to(ctc_device))


# best class per step
def greedy_decode(logits, lengths, charset):
    ids = logits.argmax(2).cpu()

    texts = []
    for i in range(ids.shape[0]):
        texts.append(charset.ctc_decode(ids[i, :int(lengths[i])].tolist()))

    return texts


# metrics, predictions and model speed
@torch.no_grad()
def evaluate(model, loader, charset, criterion, device, amp=False):
    ctc_device = ctc_device_for(device)
    model.eval()

    preds = []
    refs = []
    total_loss = 0.0
    model_time = 0.0

    for batch in loader:
        images = batch['images'].to(device, non_blocking=True)

        # wait for GPU before and after timing
        synchronize(device)
        start = time.perf_counter()
        with autocast(device, amp):
            logits = model(images)
        synchronize(device)
        model_time += time.perf_counter() - start

        loss = ctc_loss(logits, batch, model, criterion, ctc_device)
        total_loss += loss.item() * len(batch['texts'])

        preds += greedy_decode(logits, model.output_lengths(batch['widths']), charset)
        refs += batch['texts']

    metrics = all_metrics(preds, refs)
    metrics['loss'] = total_loss / len(refs)
    metrics['img_per_s'] = len(refs) / max(model_time, 1e-9)

    return metrics, preds, refs


# get model and charset from a checkpoint
def load_checkpoint(path, device):
    state = torch.load(path, map_location=device, weights_only=False)
    config = state['config']
    charset = Charset(state['charset'])

    model = build_model(state['model_name'], len(charset), height=config.get("height", 64),
                        **config.get("model_args", {})).to(device)
    model.load_state_dict(state['model'])
    model.eval()

    return model, charset, config, state


# first 200 wrong predictions
def write_errors(path, preds, refs, limit=200):
    written = 0

    with open(path, "w", encoding="utf-8") as f:
        for p, r in zip(preds, refs):
            if written == limit:
                break

            if p != r:
                f.write(f"ref:  {r}\npred: {p}\n\n")
                written += 1