"""CPU smoke test from synthetic competition files, without any external data."""

from contextlib import ExitStack, chdir, redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

import common
import prepare
import run_v4
from v4 import submission


def fixture():
    raw = common.RAW
    raw.mkdir(parents=True)
    rng = np.random.default_rng(19)
    ids = np.arange(200)
    x = rng.normal(size=(200, 245)).astype("float32")
    x[:, 0] = ids % 2
    x[::2, 135:] = np.nan
    x[1::2, 1:83] = np.nan
    nodes = pd.DataFrame(x, columns=[f"node_feature_{i + 1}" for i in range(245)])
    nodes.assign(index=ids).to_parquet(raw / "df_nodes.parquet", index=False)
    edges = pd.DataFrame(rng.normal(size=(200, 44)), columns=[f"edge_{i}" for i in range(44)])
    edges.assign(index1=ids, index2=np.roll(ids, 1)).to_parquet(
        raw / "df_edges.parquet", index=False
    )
    rows = pd.DataFrame({"task_id": ids + 10, "index": ids, "label_type": common.TARGETS * 50})
    train = rows.iloc[:180].assign(y=rng.integers(0, 2, size=180))
    train.to_csv(raw / "train.csv", index=False)
    test = rows.iloc[180:].copy()
    test.iloc[1, 1] = 180  # two tasks for the same node
    test.to_csv(raw / "test.csv", index=False)
    sample = test.iloc[::-1][["task_id"]].assign(score=0.5)
    sample.to_csv(raw / "sample_submission.csv", index=False)
    return sample.reset_index(drop=True)


class Pipeline(TestCase):
    def test_full(self):
        with TemporaryDirectory() as tmp, chdir(tmp), ExitStack() as stack:
            sample = fixture()
            stack.enter_context(patch.dict(prepare.SHAPES, nodes=(200, 245), edges=(200, 44)))
            stack.enter_context(patch.object(run_v4, "TRAIN_SIZE", (180, 180)))
            stack.enter_context(patch.object(submission, "N_TEST", len(sample)))
            stack.enter_context(patch.dict(common.V3["pretrain"], epochs=1, validation=8))
            for cfg in common.TREES.values():
                stack.enter_context(patch.dict(cfg, trees=2, threads=1))
            with redirect_stdout(StringIO()):
                run_v4.full("cpu")
            values = submission.check(run_v4.RESULT, sample)
            self.assertGreater(np.ptp(values), 0)
            with self.assertRaises(FileExistsError):
                run_v4.full("cpu")
            # A G prediction with a correct task_id and wrong pair must be rejected.
            path = common.OUT / "v4/420/test.csv"
            bad = pd.read_csv(path)
            bad.loc[0, "index"] = -1
            bad.to_csv(path, index=False)
            _, test = submission.inputs(common.RAW)
            with self.assertRaises(AssertionError):
                submission.components(common.OUT, test)
