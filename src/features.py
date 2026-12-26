"""Агрегаты без меток. Строки кэша индексируются реальным index."""

import json
import time

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.sparse import csr_matrix

from common import OUT, peak_gib


def stats(values, names, centers, group, prefix, methods):
    # group содержит реальные id центра для каждой строки values.
    df = pd.DataFrame(values, columns=names)
    grouped = df.groupby(group, sort=False)
    blocks = []
    for op in methods.split():
        result = grouped.std(ddof=0) if op == "std" else getattr(grouped, op)()
        blocks.append(result.reindex(centers).astype("float32").add_prefix(f"{prefix}_{op}_"))
    return pd.concat(blocks, axis=1)


def main():
    start = time.monotonic()
    pa.set_cpu_count(1)
    centers, x, edge, links = [
        np.load(OUT / f"{p}.npy", mmap_mode="r") for p in ["centers", "nodes", "edges", "links"]
    ]
    u, v = links
    n = len(x)
    mask = np.zeros(n, bool)
    mask[centers] = True
    idx = x[:, 0].astype(np.int8)
    nc, ec = [json.loads((OUT / f"{s}.json").read_text()) for s in ["nodes", "edges"]]
    common = np.intersect1d(*json.loads((OUT / "columns.json").read_text()))

    def save(name, *frames):
        df = pd.concat(frames, axis=1).astype("float32")
        assert df.columns.is_unique and np.array_equal(centers, df.index)
        df.to_parquet(OUT / f"{name}.parquet")
        print(name, df.shape, round(time.monotonic() - start, 2), peak_gib(), flush=True)

    deg = np.stack([np.bincount(z, minlength=n) for z in (v, u)], axis=1)
    A = csr_matrix((np.ones(len(u), np.int32), (v, u)), shape=(n, n))
    assert A.nnz == len(u)
    inc = A[centers]
    out = A.T.tocsr()[centers]
    degree = pd.DataFrame(deg[centers], index=centers, columns=["in", "out"])
    degree[["log_in", "log_out"]] = np.log1p(deg[centers])
    degree["unique"] = (inc + out).getnnz(axis=1)
    degree["mutual"] = inc.multiply(out).getnnz(axis=1)
    degree["loop"] = A.diagonal()[centers]
    parts = [degree]
    for name, dest, source in [("in", v, u), ("out", u, v)]:
        keep = mask[dest]
        center, neighbor = dest[keep], source[keep]
        d = stats(deg[neighbor], ["in", "out"], centers, center, name, "mean std min max")
        d[f"{name}_fraction1"] = pd.Series(idx[neighbor]).groupby(center).mean()
        d[f"{name}_same"] = np.where(
            idx[centers], d[f"{name}_fraction1"], 1 - d[f"{name}_fraction1"]
        )
        parts.append(d)
        save("edge_" + name, stats(edge[keep], ec, centers, center, name, "mean std min max sum"))
    save("degree", *parts)

    # < 262k x 245 float32 на входе первого порядка, около 245 MiB.
    first, delta = [], []
    for name, dest, source in [("in", v, u), ("out", u, v)]:
        keep = mask[dest]
        center, neighbor = dest[keep], source[keep]
        methods = "mean std min max" if name == "in" else "mean"
        data = stats(x[neighbor, 1:], nc[1:], centers, center, name, methods)
        first.append(data)
        avg = data.iloc[:, : len(nc) - 1].to_numpy()
        delta.append(
            pd.DataFrame(
                x[centers, 1:] - avg, index=centers, columns=[f"{name}_delta_{c}" for c in nc[1:]]
            )
        )
    save("first", *first)
    save("means", first[0].iloc[:, : len(nc) - 1], first[1])
    save("delta", *delta)

    # Только строки центров. Считаем уникальных предков, исключая возврат к себе.
    two = inc @ A
    two.data[:] = 1
    two.data[two.indices == np.repeat(centers, np.diff(two.indptr))] = 0
    two.eliminate_zeros()
    k = two.getnnz(axis=1)
    frame = pd.DataFrame({"two_count": k}, index=centers)
    cols = ["group", "in", "out"] + [nc[i] for i in common]
    values = np.column_stack([idx, deg.astype("float32"), x[:, common]])
    mean = (two.astype("float32") @ values) / np.where(k[:, None], k[:, None], np.nan)
    save("second", frame, pd.DataFrame(mean, index=centers, columns=["two_" + s for s in cols]))


if __name__ == "__main__":
    main()
