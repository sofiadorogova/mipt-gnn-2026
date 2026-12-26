import json
import resource
from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
OUT = Path("artifacts")
CONFIG = Path(__file__).resolve().parents[1] / "configs"
V3 = json.loads((CONFIG / "v3.json").read_text())
SEEDS = tuple(V3["seeds"])
TREES = json.loads((CONFIG / "trees.json").read_text())
ROUND2 = json.loads((CONFIG / "round2.json").read_text())
GNN = json.loads((CONFIG / "gnn.json").read_text())
N_TEST = 5018
KEY = ["index", "label_type"]
TARGETS = [f"label_{i}" for i in range(3, 7)]


def tasks():
    train, test = [pd.read_csv(RAW / f"{p}.csv") for p in ("train", "test")]
    all_rows = pd.concat([train, test])
    assert not all_rows[KEY + ["task_id"]].isna().any().any()
    assert all_rows.task_id.is_unique and not all_rows.duplicated(KEY).any()
    assert not set(train["index"]).intersection(test["index"])
    assert set(train.y) == {0, 1} and set(all_rows.label_type) == set(TARGETS)
    return train, test


def peak_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
