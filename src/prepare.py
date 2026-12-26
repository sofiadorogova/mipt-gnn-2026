import json
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from common import OUT, RAW, peak_gib, tasks

SHAPES = {"nodes": (3345036, 245), "edges": (3907086, 44)}


def columns(nodes):
    """Reproduce the EDA column selection without materializing the group tables."""
    names = json.loads((OUT / "nodes.json").read_text())
    assert names[0] == "node_feature_1"
    counts = np.zeros((2, len(names)), dtype=np.int64)
    for start in range(0, len(nodes), 65536):
        block = nodes[start : start + 65536]
        assert np.isin(block[:, 0], [0, 1]).all()
        for k in (0, 1):
            values = block[block[:, 0] == k]
            assert not np.isinf(values).any()
            counts[k] += np.isfinite(values).sum(axis=0)
    assert ((counts == 0) | (counts == counts[:, :1])).all()
    cols = [(np.flatnonzero(row[1:]) + 1).tolist() for row in counts]
    assert list(map(len, cols)) == [134, 162]
    (OUT / "columns.json").write_text(json.dumps(cols))


def cache(name, keys, size):
    f = pq.ParquetFile(RAW / f"df_{name}.parquet")
    cols = [c for c in f.schema_arrow.names if c not in keys]
    assert (f.metadata.num_rows, len(cols)) == size
    print(name, size, cols[:2], cols[-2:])
    (OUT / f"{name}.json").write_text(json.dumps(cols))
    arr = np.lib.format.open_memmap(OUT / f"{name}.npy", "w+", dtype="float32", shape=size)
    start = 0
    for batch in f.iter_batches(65536, columns=cols, use_threads=False):
        stop = start + len(batch)
        for i, col in enumerate(batch.columns):
            arr[start:stop, i] = col.to_numpy(zero_copy_only=False)
        start = stop
    assert stop == size[0]
    arr.flush()
    return [f.read(columns=[k], use_threads=False)[0].to_numpy() for k in keys]


def run():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    start = time.monotonic()
    train, test = tasks()
    (ids,) = cache("nodes", ["index"], SHAPES["nodes"])
    assert np.array_equal(ids, np.arange(len(ids)))
    centers = np.union1d(train["index"], test["index"])
    assert centers.min() >= 0 and centers.max() < len(ids)
    np.save(OUT / "centers.npy", centers)
    x = np.load(OUT / "nodes.npy", mmap_mode="r")
    columns(x)
    pd.DataFrame(
        x[centers], index=centers, columns=json.loads((OUT / "nodes.json").read_text())
    ).to_parquet(OUT / "raw.parquet")
    edge = np.stack(cache("edges", ["index1", "index2"], SHAPES["edges"]))
    assert 0 <= edge.min() and edge.max() < len(ids)
    np.save(OUT / "links.npy", edge)
    print(time.monotonic() - start, peak_gib())
