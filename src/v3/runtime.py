import json
import math
import time

import torch

from common import OUT

ROOT = OUT / "v3"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    if path.suffix == ".pt":
        torch.save(value, temp)
    elif path.suffix == ".parquet":
        value.to_parquet(temp, index=False)
    else:
        temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def amp(device):
    return torch.autocast(
        device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda" and torch.cuda.is_bf16_supported(),
    )


def schedule(opt, cfg, step, batches):
    warm = batches * cfg["warmup"]
    total = batches * cfg["epochs"]
    scale = (
        (step + 1) / warm
        if step < warm
        else (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1))) / 2
    )
    for group in opt.param_groups:
        group["lr"] = group.setdefault("base_lr", group["lr"]) * scale


def progress(device, start, epoch, total, **values):
    seconds = time.monotonic() - start
    return dict(
        epoch=epoch,
        seconds=round(seconds, 3),
        eta_s=round(seconds * (total - epoch)),
        peak_MiB=round(torch.cuda.max_memory_allocated(device) / 2**20)
        if device.type == "cuda"
        else 0,
        **values,
    )
