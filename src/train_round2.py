"""Full CPU OneHop fits from round 2, with the round 3 prediction layout."""

import numpy as np
import pandas as pd
import torch
from torch import nn

from common import KEY, OUT, ROUND2, SEEDS, TARGETS, tasks
from onehop import Bidirectional, OneHop, neighborhood


def inputs(data, a, b):
    ref = data.loc[a["index"].unique()]
    scale = pd.DataFrame({"mean": ref.mean(), "std": ref.std().clip(lower=0.1)})
    x = ((data - scale["mean"]) / scale["std"]).fillna(0).clip(-4, 4)
    x.insert(0, "position", np.arange(len(x), dtype=np.float32))

    def part(d):
        idx = pd.Index(TARGETS).get_indexer(d.label_type)
        assert idx.min() >= 0
        return torch.tensor(x.loc[d["index"]].to_numpy()), torch.tensor(idx)

    return (*part(a), torch.tensor(a.y.to_numpy(), dtype=torch.float32), *part(b))


def fit(batch, cache, seed, cfg):
    train, cols, y, valid, vcols = batch
    torch.manual_seed(seed)
    if cfg["variant"] == "lr":
        model = OneHop(train.shape[1] - 1, cache[0])
    else:
        assert cfg["variant"] == "both"
        model = Bidirectional(train.shape[1] - 1, cache)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    scores = {}
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for ids in torch.randperm(len(train)).split(cfg["batch"]):
            if len(ids) == 1:
                continue
            logits = model(train[ids])[torch.arange(len(ids)), cols[ids]]
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            scores[f"e{epoch}"] = model(valid)[torch.arange(len(valid)), vcols].sigmoid().numpy()
    return scores


def run():
    torch.set_num_threads(ROUND2["threads"])
    train, test = tasks()
    data = pd.read_parquet(OUT / "raw.parquet")
    batch = inputs(data, train, test)
    cache = [neighborhood(data.index.to_numpy(), outgoing=b) for b in (False, True)]
    for name, lr in ROUND2["components"].items():
        cfg = dict(ROUND2, variant=name, lr=lr)
        for seed in SEEDS:
            print("OneHop", name, seed)
            path = OUT / "round3/full" / name / str(seed)
            path.mkdir(parents=True)
            scores = fit(batch, cache, seed, cfg)
            test[KEY].assign(**scores).to_parquet(path / "test.parquet", index=False)
