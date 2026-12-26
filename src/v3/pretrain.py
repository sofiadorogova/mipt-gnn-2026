"""Feature-only transductive training. No access to target tables."""

import json
import math
import time

import numpy as np
import torch
from torch import nn

from common import OUT
from common import V3 as CFG

from .encoder import NodeEncoder
from .runtime import ROOT, amp, progress, schedule, write


def features(device, cfg):
    nodes = np.load(OUT / "nodes.npy", mmap_mode="r")
    cols = json.loads((OUT / "columns.json").read_text())
    assert nodes.shape[1] == 245 and [len(c) for c in cols] == [134, 162]
    assert json.loads((OUT / "nodes.json").read_text())[0] == "node_feature_1"
    types = nodes[:, 0].copy()
    assert np.isin(types, [0, 1]).all()
    train, valid, stats = [], [], []
    rng = np.random.default_rng(cfg["seed"])
    for k, c in enumerate(cols):
        ids = rng.permutation(np.flatnonzero(types == k))
        available = np.zeros(245, dtype=bool)
        available[[0, *c]] = True
        assert 0 not in c and available.sum() == len(c) + 1
        x = torch.empty((len(ids), len(c)), device=device)
        for i in range(0, len(ids), 65536):
            a = nodes[ids[i : i + 65536]]
            assert np.isnan(a[:, ~available]).all() and np.isfinite(a[:, available]).all()
            x[i : i + len(a)].copy_(torch.from_numpy(a[:, c].copy()))
        n = cfg["validation"] // 2
        std, mean = torch.std_mean(x[n:], dim=0, correction=0)
        std.clamp_min_(0.1)
        stats.append(dict(cols=c, mean=mean.cpu(), std=std.cpu(), valid_ids=torch.tensor(ids[:n])))
        x.sub_(mean).div_(std).clamp_(-5, 5)
        train.append(x[n:])
        valid.append(x[:n])
    return train, valid, stats


class Reconstruction(nn.Module):
    def __init__(self, widths):
        super().__init__()
        self.encoder = NodeEncoder(widths)
        self.decoders = nn.ModuleList(nn.Linear(128, w) for w in widths)

    def forward(self, xs, masks):
        z = torch.cat([self.encoder.project(k, x, m) for k, (x, m) in enumerate(zip(xs, masks))])
        hidden = self.encoder.shared(z).split([len(x) for x in xs])
        losses = [
            nn.functional.smooth_l1_loss(head(h).float(), x, reduction="none") * m
            for x, m, h, head in zip(xs, masks, hidden, self.decoders)
        ]
        return sum(v.sum() for v in losses), sum(m.sum() for m in masks).clamp_min(1)


def run(device):
    cfg = CFG["pretrain"]
    path = ROOT / "pretrain"
    torch.manual_seed(cfg["seed"])
    final = path / "encoder.pt"
    print("SSL", device, cfg, flush=True)
    train, valid, stats = features(device, cfg)
    model = Reconstruction([x.size(1) for x in train]).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
        fused=device.type == "cuda",
    )
    history = []
    total = sum(map(len, train))
    batches = math.ceil(total / cfg["batch"])
    # Mix both types proportionally in every batch, covering all rows exactly once.
    cuts = [min(i * cfg["batch"], total) for i in range(batches + 1)]
    offsets = [round(i * len(train[0]) / total) for i in cuts]
    bounds = list(zip(offsets, [a - b for a, b in zip(cuts, offsets)]))

    def masks(xs):
        return [torch.rand(x.shape, device=device) < cfg["mask"] for x in xs]

    torch.manual_seed(cfg["seed"])
    vm = masks(valid)
    for epoch in range(1, cfg["epochs"] + 1):
        start = time.monotonic()
        torch.manual_seed(cfg["seed"] + epoch)
        model.train()
        orders = [torch.randperm(len(x), device=device) for x in train]
        sums = torch.zeros(2, device=device)
        for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
            xs = [x[o[left:right]] for x, o, left, right in zip(train, orders, a, b)]
            schedule(opt, cfg, (epoch - 1) * batches + i, batches)
            opt.zero_grad(set_to_none=True)
            with amp(device):
                loss, count = model(xs, masks(xs))
            (loss / count).backward()
            opt.step()
            sums += torch.stack((loss.detach(), count))
        model.eval()
        with torch.no_grad(), amp(device):
            val, n = model(valid, vm)
        row = progress(
            device,
            start,
            epoch,
            cfg["epochs"],
            loss=float(sums[0] / sums[1]),
            valid=float(val / n),
        )
        assert math.isfinite(row["loss"] + row["valid"])
        history.append(row)
        write(path / "history.json", history)
        print("SSL", row, flush=True)
    write(
        final,
        dict(encoder=model.encoder.state_dict(), stats=stats, history=history),
    )
