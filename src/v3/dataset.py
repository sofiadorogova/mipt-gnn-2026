"""Reuse OneHop's direction and slot indexing, keeping a compact table of nodes."""

import numpy as np
import pandas as pd
import torch

from common import OUT, TARGETS
from onehop import build_cache


def graph(device, stats):
    nodes, edges, links, centers = [
        np.load(OUT / f"{k}.npy", mmap_mode="r") for k in ("nodes", "edges", "links", "centers")
    ]
    ids, eids = np.arange(len(nodes))[:, None], np.arange(len(edges))[:, None]
    caches = [build_cache(centers, ids, eids, links, outgoing=k) for k in (False, True)]
    used = np.unique(np.concatenate([centers] + [a[:, 0].numpy() for _, a in caches]))
    pos = np.full(len(nodes), -1, dtype=np.int64)
    pos[used] = np.arange(len(used))
    raw = nodes[used]
    packed = np.zeros((len(used), 1 + max(len(s["cols"]) for s in stats)), np.float32)
    packed[:, 0] = raw[:, 0]
    for k, s in enumerate(stats):
        idx = np.flatnonzero(raw[:, 0] == k)
        x = raw[np.ix_(idx, s["cols"])]
        packed[idx, 1 : 1 + x.shape[1]] = ((x - s["mean"].numpy()) / s["std"].numpy()).clip(-5, 5)
    assert np.isfinite(packed).all()
    directions = []
    for lookup, pairs in caches:
        neighbors, rows = pairs.numpy().T
        slots = lookup.clamp_min(0).numpy()
        directions.append(
            (
                torch.tensor(pos[neighbors][slots], device=device),
                torch.tensor(edges[rows][slots], device=device),
                lookup.to(device) >= 0,
            )
        )
    return (
        torch.tensor(packed, device=device),
        torch.tensor(pos[centers], device=device),
        directions,
    )


def pairs(frame, device):
    ids = pd.Index(np.load(OUT / "centers.npy")).get_indexer(frame["index"])
    tasks = pd.Index(TARGETS).get_indexer(frame.label_type)
    assert ids.min() >= 0 and tasks.min() >= 0
    return torch.tensor(np.column_stack((ids, tasks)), device=device)
