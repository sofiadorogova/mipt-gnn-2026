"""Rebuild V4 from per-seed predictions in the original full-training layout."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from common import KEY, N_TEST, SEEDS, TARGETS, TREES

if not __debug__:
    raise RuntimeError("Запустите без -O для обязательной проверки прогнозов")

COLS = ["task_id", "score"]


def csv(path):
    frame = pd.read_csv(path, float_precision="round_trip", skip_blank_lines=False)
    assert isinstance(frame.index, pd.RangeIndex), path
    return frame


def align(frame, expected, keys):
    assert len(frame) == len(expected)
    assert not frame[keys].isna().any().any() and not expected[keys].isna().any().any()
    indexed = frame.set_index(keys, verify_integrity=True)
    ref = expected.set_index(keys, verify_integrity=True).index
    assert indexed.index.difference(ref).empty, keys
    return indexed.loc[ref].reset_index()


def checked(series):
    scores = series.to_numpy(dtype=np.float64)
    assert np.isfinite(scores).all() and scores.min() >= 0 and scores.max() <= 1
    return scores


def inputs(data):
    sample = csv(data / "sample_submission.csv")
    assert list(sample) == COLS and len(sample) == N_TEST
    test = align(csv(data / "test.csv"), sample, ["task_id"])
    assert not test.duplicated(KEY).any() and test[KEY].notna().all().all()
    assert test.label_type.isin(TARGETS).all()
    return sample, test


def components(root, test):
    def pairs(path, column="score"):
        frame = pd.read_parquet(root / path, columns=[*KEY, column])
        return checked(align(frame, test, KEY)[column])

    # V1 blend order matters for the last bits of the result.
    terms = []
    for name in ("means", "lgb", "raw"):
        cfg = TREES[name]
        for seed in cfg["seeds"]:
            path = f"{name}_full_{seed}_{cfg['trees']}/test.parquet"
            terms.append(pairs(path) / len(cfg["seeds"]))
    trees = np.sum(terms, axis=0) / 3

    def average(pattern, column="score"):
        return np.mean([pairs(pattern.format(s), column) for s in SEEDS], axis=0, dtype=np.float64)

    incoming = average("round3/full/lr/{}/test.parquet", "e4")
    both = average("round3/full/both/{}/test.parquet", "e4")
    neural = average("v3/full/{}/f0/test.parquet")
    parts = []
    for seed in SEEDS[:3]:
        pred = align(csv(root / f"v4/{seed}/test.csv"), test, ["task_id"])
        pd.testing.assert_frame_equal(pred[KEY], test[KEY])
        parts.append(checked(pred.score))
    gat = np.mean(parts, axis=0, dtype=np.float64)
    return trees, incoming, both, neural, gat


def blend(trees, incoming, both, neural, gat):
    v2 = 0.5 * (trees + 0.5 * (incoming + both))
    return 0.80 * v2 + 0.10 * neural + 0.10 * gat


def check(path, sample, reference=None):
    frame = csv(path)
    assert list(frame) == COLS and frame.task_id.equals(sample.task_id)
    assert len(frame) == len(sample) and frame.task_id.is_unique
    assert len(path.read_bytes().splitlines()) == len(sample) + 1
    scores = checked(frame.score)
    if reference is not None:
        error = np.max(np.abs(scores - reference))
        assert error <= 1e-10, error
        print("max |Δ| =", error)
    print(
        path, len(frame), scores.min(), scores.max(), hashlib.sha256(path.read_bytes()).hexdigest()
    )
    return scores


def publish(sample, values, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        sample.assign(score=values).to_csv(staged, index=False, float_format="%.16e")
        check(staged, sample, values)
        try:
            os.link(staged, dest)
        except FileExistsError:
            if dest.read_bytes() != staged.read_bytes():
                raise FileExistsError(
                    f"Существующий файл сохранён. Укажите другой --output для blend: {dest}"
                )
    finally:
        staged.unlink()
    print("CSV", dest)


def assemble(data, root, dest):
    sample, test = inputs(data)
    publish(sample, blend(*components(root, test)), dest)
