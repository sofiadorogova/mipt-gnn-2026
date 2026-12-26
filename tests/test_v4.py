"""Local regression checks for key alignment and safe publication."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pandas as pd

from v4 import submission


class TestV4(TestCase):
    def setUp(self):
        self.sample = pd.DataFrame({"task_id": [13, 4, 6], "score": [0.5] * 3})

    def test_id_order(self):
        pred = self.sample.assign(score=[0.1, 0.2, 0.3]).iloc[::-1]
        result = submission.align(pred, self.sample, ["task_id"])
        np.testing.assert_array_equal(result.score, [0.1, 0.2, 0.3])
        for ids in ([13, 13, 6], [13, 8, 6], [4, None, 6]):
            with self.assertRaises((ValueError, AssertionError)):
                submission.align(pred.assign(task_id=ids), self.sample, ["task_id"])
        with self.assertRaises(AssertionError):
            submission.align(pred.iloc[:2], self.sample, ["task_id"])

    def test_values(self):
        for bad in (np.nan, np.inf, -np.inf, -0.01, 1.001):
            with self.assertRaises(AssertionError):
                submission.checked(pd.Series([0.0, 1.0, bad]))

    def test_pairs(self):
        truth = pd.DataFrame({"index": [7, 7, 3], "label_type": ["label_3", "label_4", "label_3"]})
        pred = truth.assign(score=[0.2, 0.1, 0.3]).iloc[::-1]
        result = submission.align(pred, truth, submission.KEY)
        np.testing.assert_array_equal(result.score, [0.2, 0.1, 0.3])
        with self.assertRaises(ValueError):
            submission.align(pred.iloc[[0, 0, 1]], truth, submission.KEY)

    def test_formula(self):
        values = np.random.default_rng(42).random((5, 20))
        weights = [0.4, 0.2, 0.2, 0.1, 0.1]
        np.testing.assert_allclose(submission.blend(*values), weights @ values, rtol=0, atol=1e-15)

    def test_publish(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "submission_v4.csv"
            values = np.array([0.1234567890123456, 0.2, 0.3])
            submission.publish(self.sample, values, dest)
            previous = dest.read_bytes()
            submission.publish(self.sample, values, dest)
            with self.assertRaises(FileExistsError):
                submission.publish(self.sample, values[::-1], dest)
            self.assertEqual(dest.read_bytes(), previous)
            with self.assertRaises(AssertionError):
                submission.check(dest, self.sample.iloc[::-1])
            with self.assertRaises(AssertionError):
                submission.publish(self.sample, np.array([0.2, 1.1, 0.4]), dest)
            self.assertEqual(list(Path(tmp).iterdir()), [dest])

    def test_recipe(self):
        import common as c

        self.assertEqual(c.SEEDS, (420, 402, 2026, 7, 17, 37, 73, 101))
        self.assertEqual(c.ROUND2["components"], {"lr": 0.002, "both": 0.003})
        self.assertEqual(c.ROUND2["epochs"], 4)
        self.assertEqual((c.GNN["epochs"], c.GNN["lr"]), (4, 0.01))
        self.assertEqual((c.V3["train"]["epochs"], c.V3["full_epochs"]), (15, 5))
        self.assertEqual(
            {k: (v["trees"], v["seeds"]) for k, v in c.TREES.items()},
            {"raw": (125, [420]), "means": (250, [420, 402, 2026]), "lgb": (75, [420])},
        )

    def test_bad_csv(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            for bad in (
                self.sample.rename(columns={"score": "prediction"}),
                self.sample.iloc[:-1],
                self.sample.assign(task_id=[13, 4, 4]),
                self.sample.assign(score=[0.1, np.inf, 0.9]),
                self.sample.assign(score=[0.1, np.nan, 0.9]),
                self.sample.assign(score=[0.1, 1.01, 0.9]),
            ):
                bad.to_csv(path, index=False)
                with self.assertRaises(AssertionError):
                    submission.check(path, self.sample)
