"""OneHop. Индексы батча адресуют локальные позиции, а не ID вершин."""

import numpy as np
import torch
from torch import nn

from common import OUT


def build_cache(centers, nodes, edges, links, use_edges=True, outgoing=False):
    centers = np.asarray(centers, dtype=np.int64)
    if centers.ndim != 1 or len(np.unique(centers)) != len(centers):
        raise ValueError("Expected unique center IDs")
    if np.any((centers < 0) | (centers >= len(nodes))):
        raise IndexError("Center outside graph")
    neighbor, center = links[::-1] if outgoing else links
    position = np.full(len(nodes), -1, dtype=np.int64)
    position[centers] = np.arange(len(centers))
    local = position[center]
    rows = np.flatnonzero(local >= 0)
    rows = rows[np.argsort(local[rows], kind="stable")]
    ids = local[rows]
    counts = np.bincount(ids, minlength=len(centers))
    slots = np.arange(len(rows)) - (counts.cumsum() - counts)[ids]
    lookup = np.full((len(centers), counts.max(initial=1)), -1, dtype=np.int64)
    lookup[ids, slots] = np.arange(len(rows))
    messages = np.nan_to_num(nodes[neighbor[rows]])
    if use_edges:
        messages = np.column_stack([messages, edges[rows]])
    if not len(rows):
        messages = np.zeros((1, messages.shape[1]), dtype=messages.dtype)
    return torch.from_numpy(lookup), torch.from_numpy(messages)


def neighborhood(centers, use_edges=True, outgoing=False):
    arrays = [np.load(OUT / f"{p}.npy", mmap_mode="r") for p in ("nodes", "edges", "links")]
    return build_cache(centers, *arrays, use_edges, outgoing)


def pool(msg, mask, weights=None):
    clean = msg.masked_fill(~mask, 0)
    if weights is None:
        mean = clean.sum(1) / mask.sum(1).clamp_min(1)
    else:
        w = weights.masked_fill(~mask, 0)
        mean = (clean * w).sum(1) / w.sum(1).clamp_min(1e-8)
    maximum = msg.masked_fill(~mask, -torch.inf).amax(1).masked_fill(~mask.any(1), 0)
    return mean, maximum


class OneHop(nn.Module):
    def __init__(self, width, cache):
        super().__init__()
        self.register_buffer("lookup", cache[0], persistent=False)
        self.register_buffer("attributes", cache[1], persistent=False)
        self.root = nn.Sequential(
            nn.Dropout(0.20), nn.Linear(width, 96), nn.BatchNorm1d(96), nn.ReLU()
        )
        self.message = nn.Sequential(
            nn.Linear(self.attributes.shape[1], 48), nn.LayerNorm(48), nn.ReLU()
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(192),
            nn.Dropout(0.5),
            nn.Linear(192, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(64, 4),
        )

    def forward(self, batch):
        root = self.root(batch[:, 1:])
        index = self.lookup[batch[:, 0].long()]
        msg = self.message(self.attributes[index.clamp_min(0)])
        return self.head(torch.cat([root, *pool(msg, (index >= 0).unsqueeze(-1))], dim=1))


class Bidirectional(OneHop):
    """Round 2 variant 'both'. Keep the original order of parameter initialization."""

    def __init__(self, width, caches):
        super().__init__(width, caches[0])
        self.head[0] = nn.BatchNorm1d(288)
        self.head[2] = nn.Linear(288, 64)
        self.register_buffer("out_lookup", caches[1][0], persistent=False)
        self.register_buffer("out_attr", caches[1][1], persistent=False)

    def forward(self, batch):
        idx = batch[:, 0].long()
        root = self.root(batch[:, 1:])

        def aggregate(index, attrs):
            msg = self.message(attrs[index.clamp_min(0)])
            return pool(msg, (index >= 0).unsqueeze(-1))

        incoming = aggregate(self.lookup[idx], self.attributes)
        outgoing = aggregate(self.out_lookup[idx], self.out_attr)
        return self.head(torch.cat([root, *incoming, *outgoing], dim=1))
