"""Full training of M. Stop at epoch five on the original 15-epoch schedule."""

import math
import time

import torch
from torch import nn

from common import KEY, tasks
from common import V3 as CFG

from .dataset import graph, pairs
from .model import OneHopMMoE
from .runtime import ROOT, amp, progress, schedule, write

SSL = ROOT / "pretrain/encoder.pt"


def network(ssl, device):
    model = OneHopMMoE([len(s["cols"]) for s in ssl["stats"]])
    model.encoder.load_state_dict(ssl["encoder"])
    return model.to(device)


@torch.no_grad()
def predict(model, g, batch):
    model.eval()
    with amp(batch.device):
        logits = torch.cat([model(g, x) for x in batch.split(512)])
    p = logits.sigmoid().cpu()
    assert torch.isfinite(p).all()
    return p


def fit(path, seed, train, g, ssl, device):
    epochs = CFG["full_epochs"]
    cfg = CFG["train"]
    torch.manual_seed(seed)
    x = pairs(train, device)
    y = torch.tensor(train.y.to_numpy(), device=device, dtype=torch.float32)
    model = network(ssl, device)
    other = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW(
        [
            dict(params=model.encoder.parameters(), lr=cfg["encoder_lr"]),
            dict(params=other, lr=cfg["lr"]),
        ],
        weight_decay=cfg["weight_decay"],
        fused=device.type == "cuda",
    )
    batches = math.ceil(len(x) / cfg["batch"])
    history = []
    criterion = nn.BCEWithLogitsLoss()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        torch.manual_seed(seed + epoch * 100000)
        model.train()
        frozen = epoch <= cfg["freeze"]
        model.encoder.train(not frozen).requires_grad_(not frozen)
        total = torch.zeros((), device=device)
        for i, ids in enumerate(torch.randperm(len(x), device=device).split(cfg["batch"])):
            schedule(opt, cfg, (epoch - 1) * batches + i, batches)
            opt.zero_grad(set_to_none=True)
            with amp(device):
                loss = criterion(model(g, x[ids]), y[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            opt.step()
            total += loss.detach() * len(ids)
        row = progress(device, start, epoch, epochs, loss=float(total / len(x)))
        assert math.isfinite(row["loss"])
        history.append(row)
        print(device, path, row, flush=True)
    write(path / "history.json", history)
    write(path / "last.pt", dict(seed=seed, epoch=epochs, raw=model.state_dict()))


def run(device):
    train, test = tasks()
    ssl = torch.load(SSL, map_location="cpu", weights_only=True)
    g = graph(device, ssl["stats"])
    batch = pairs(test, device)
    for seed in CFG["seeds"]:
        path = ROOT / "full" / str(seed) / "f0"
        fit(path, seed, train, g, ssl, device)
        state = torch.load(path / "last.pt", map_location="cpu", weights_only=True)
        assert state["seed"] == seed and state["epoch"] == CFG["full_epochs"]
        model = network(ssl, device)
        model.load_state_dict(state["raw"])
        prob = predict(model, g, batch).numpy()
        write(path / "test.parquet", test[KEY].assign(score=prob))
