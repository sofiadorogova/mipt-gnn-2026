"""Full GATv2, FP32 on CPU, four threads as in the original V4."""

import json
import time

import numpy as np
import pandas as pd
import torch

import gnn
from common import GNN, KEY, OUT, RAW, SEEDS, tasks


def run():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    for seed in SEEDS[:3]:
        fit(seed)


def fit(seed):
    device = "cpu"
    train, test = tasks()
    cfg = dict(GNN, seed=seed)
    columns = json.loads((OUT / "columns.json").read_text())
    path = OUT / "v4" / str(seed)
    path.mkdir(parents=True)
    data = gnn.graph()
    ids = np.random.default_rng(seed).permutation(train["index"].unique())
    batches = gnn.loader(data, ids, cfg)
    infer = gnn.loader(data, test["index"].unique(), cfg)
    model = gnn.GeneralGNN(cfg, columns).to(device)
    labels = gnn.training_labels(data.num_nodes, train)
    assert (labels[test["index"].unique()] == -100).all()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, cfg["milestones"], gamma=cfg["gamma"])
    loss = torch.nn.CrossEntropyLoss(
        reduction="sum", ignore_index=-100, label_smoothing=cfg["smoothing"]
    )
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        tic = time.monotonic()
        lr = opt.param_groups[0]["lr"]
        assert lr == 0.01
        value = gnn.train_epoch(model, batches, labels, opt, loss, cfg, device)
        sched.step()
        entry = dict(epoch=epoch, lr=lr, loss=value, seconds=time.monotonic() - tic)
        print(seed, entry, flush=True)
        history.append(entry)
        (path / "history.json").write_text(json.dumps(history, indent=2))
    torch.save(model.state_dict(), path / "epoch4.pt")
    pred = gnn.predict(model, infer, test, device)
    assert len(pred) == len(test) and pred.score.between(0, 1).all()
    rows = test.merge(pred, on=KEY, validate="1:1")
    sample = pd.read_csv(RAW / "sample_submission.csv")
    assert len(rows) == len(sample) and set(rows.task_id) == set(sample.task_id)
    rows = sample[["task_id"]].merge(rows, on="task_id", validate="1:1")
    rows["score"] = rows.score.astype("float64")
    rows.to_csv(path / "test.tmp", index=False, float_format="%.17g")
    (path / "test.tmp").replace(path / "test.csv")
