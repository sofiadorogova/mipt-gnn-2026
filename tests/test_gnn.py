import json
import unittest

import pandas as pd
import torch
from torch_geometric.data import Data

from common import CONFIG
from gnn import GeneralGNN, loader, predict, training_labels


class GraphChecks(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((CONFIG / "gnn.json").read_text())
        self.columns = [[0, 1], [1, 2]]
        self.data = Data(
            x=torch.arange(12).view(4, 3).float() / 8,
            node_type=torch.tensor([0, 1, 0, 1]),
            edge_attr=torch.ones(3, 44),
            edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]]),
        )

    def test_direction_pairs_and_missing(self):
        batch = next(iter(loader(self.data, [2], self.cfg)))
        self.assertEqual(batch.n_id.tolist(), [2, 1, 0])
        self.assertEqual(batch.n_id[batch.edge_index].tolist(), [[1, 0], [2, 1]])
        pairs = pd.DataFrame(
            {
                "index": [1, 2, 2],
                "label_type": ["label_6", "label_3", "label_5"],
                "y": [1, 0, 1],
            }
        )
        labels = training_labels(4, pairs)
        self.assertEqual(labels[2].tolist(), [0, -100, 1, -100])
        self.assertTrue((labels[[0, 3]] == -100).all())
        logits = torch.zeros(4, 2, requires_grad=True)
        torch.nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.001, reduction="sum")(
            logits, labels[2]
        ).backward()
        self.assertEqual(logits.grad.abs().sum(1).nonzero().flatten().tolist(), [0, 2])
        model = GeneralGNN(self.cfg, self.columns).eval()
        batches = loader(self.data, [2, 1], self.cfg)
        batch = next(iter(batches))
        self.assertEqual(batch.n_id[: batch.batch_size].tolist(), [2, 1])
        out = model(batch)
        pred = predict(model, batches, pairs, "cpu")
        for i, row in pred.iterrows():
            pos = [2, 1].index(row["index"])
            self.assertEqual(row.score, out[row.label_type][pos].softmax(0)[1].item())
