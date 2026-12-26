"""GeneralGNN из HW3 с потоковым NeighborLoader и отдельной таблицей ответов."""

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import GATv2Conv

from common import KEY, OUT, TARGETS


class GeneralGNN(nn.Module):
    def __init__(self, cfg, columns):
        super().__init__()
        torch.manual_seed(cfg["seed"])
        self.columns = columns
        h = cfg["hidden"]
        self.pre = nn.ModuleList(nn.Linear(len(c), h) for c in columns)
        self.post = nn.Sequential(nn.ReLU(), nn.Dropout(cfg["dropout"]))
        self.blocks = nn.ModuleList()
        width = h
        for sizes in (cfg["conv1"], cfg["conv2"]):
            # Preserve self-loops and their original attributes.
            layer = GATv2Conv(
                width,
                sum(sizes.values()) // 4,
                heads=4,
                edge_dim=44,
                add_self_loops=False,
                residual=True,
            )
            self.blocks.append(nn.ModuleDict({"attention": layer}))
            width = sum(sizes.values())
        self.heads = nn.ModuleDict({t: nn.Linear(width, 2) for t in TARGETS})

    def forward(self, data):
        x = data.x.new_zeros((len(data.x), self.pre[0].out_features))
        for k, cols in enumerate(self.columns):
            mask = data.node_type == k
            x[mask] = self.pre[k](data.x[mask][:, cols])
        x = self.post(x)
        for block in self.blocks:
            x = self.post(block["attention"](x, data.edge_index, edge_attr=data.edge_attr))
        return {t: head(x) for t, head in self.heads.items()}


def graph():
    def tensor(p):
        return torch.from_numpy(np.load(OUT / f"{p}.npy", mmap_mode="c"))

    x = tensor("nodes")
    return Data(
        x=x,
        edge_index=tensor("links"),
        node_type=x[:, 0].short(),
        edge_attr=tensor("edges"),
    )


def loader(data, ids, cfg):
    return NeighborLoader(
        data,
        input_nodes=torch.as_tensor(ids, dtype=torch.long),
        num_neighbors=cfg["neighbors"],
        batch_size=cfg["batch"],
        shuffle=False,
        num_workers=0,
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )


def train_epoch(model, batches, labels, opt, loss_fn, cfg, device):
    model.train()
    total = 0.0
    for batch in batches:
        size = batch.batch_size
        y = labels[batch.n_id[:size]].to(device)
        assert (y != -100).any(1).all()
        opt.zero_grad()
        outs = model(batch.to(device))
        loss = sum(loss_fn(outs[t][:size], y[:, i]) for i, t in enumerate(TARGETS)) / cfg["batch"]
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"], error_if_nonfinite=True)
        opt.step()
        total += loss.item()
    return total / len(batches)


@torch.no_grad()
def predict(model, batches, pairs, device):
    model.eval()
    rows = []
    for batch in batches:
        size = batch.batch_size
        ids = batch.n_id[:size].numpy()
        outs = model(batch.to(device))
        rows.append(
            pd.DataFrame(
                {
                    "index": ids,
                    **{t: outs[t][:size].softmax(1)[:, 1].cpu().numpy() for t in TARGETS},
                }
            )
        )
    frame = pd.concat(rows).melt(id_vars="index", var_name="label_type", value_name="score")
    assert frame.shape[0] == 4 * pairs["index"].nunique()
    return pairs[KEY].merge(frame, how="left", on=KEY, validate="1:1")


def training_labels(n, pairs):
    labels = torch.full((n, 4), -100, dtype=torch.long)
    y = pairs.pivot(index="index", columns="label_type", values="y").reindex(columns=TARGETS)
    labels[y.index.to_numpy()] = torch.tensor(y.fillna(-100).to_numpy(), dtype=torch.long)
    assert int((labels != -100).sum()) == len(pairs)
    return labels
