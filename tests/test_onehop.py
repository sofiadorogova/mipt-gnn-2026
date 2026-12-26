import unittest

import numpy as np
import torch

from onehop import OneHop, build_cache, pool


class TestCache(unittest.TestCase):
    def cache(self, c, **kwargs):
        return build_cache(
            c,
            np.arange(100, dtype="f")[:, None],
            np.array([[9], [8], [7]], dtype="f"),
            np.array([[1, 2, 3], [5, 4, 4]]),
            **kwargs,
        )

    def test_permutations(self):
        for c in [[5, 4], [4, 5], [5, 99, 4]]:
            i, m = self.cache(c)
            for node, row in zip(c, i):
                self.assertEqual(
                    m[row[row >= 0]].tolist(), {5: [[1, 9]], 4: [[2, 8], [3, 7]], 99: []}[node]
                )
        i, m = self.cache([4, 5])
        self.assertEqual(i.tolist(), [[0, 1], [2, -1]])
        self.assertEqual(m.tolist(), [[2, 8], [3, 7], [1, 9]])
        with self.assertRaises(ValueError):
            self.cache([4, 4])

    def test_direction(self):
        i, m = self.cache([3, 1, 5], outgoing=True)
        self.assertEqual(i.tolist(), [[0], [1], [-1]])
        self.assertEqual(m.tolist(), [[4, 7], [5, 9]])
        self.assertEqual(self.cache([4, 5], use_edges=False)[1].shape[1], 1)

    def test_padding(self):
        x = torch.tensor([[[-2.0], [77.0]], [[1.0], [2.0]]], requires_grad=True)
        mask = torch.tensor([[[True], [False]], [[False], [False]]])
        for w in [None, torch.ones_like(x) * 0.5]:
            avg, high = pool(x, mask, w)
            for p in (avg, high):
                self.assertEqual(p.tolist(), [[-2.0], [0.0]])
            (avg + high).sum().backward()
        self.assertEqual(x.grad.tolist(), [[[4.0], [0.0]], [[0.0], [0.0]]])

    def test_empty_and_seed(self):
        out = []
        for _ in range(2):
            torch.manual_seed(42)
            net = OneHop(1, self.cache([99, 98])).eval().double()
            self.assertNotIn("attributes", net.state_dict())
            self.assertEqual(net.attributes.dtype, torch.float64)
            out.append(net(torch.tensor([[0.0, 1.0], [1.0, 1.0]], dtype=torch.float64)))
        self.assertTrue(torch.isfinite(out[0]).all())
        torch.testing.assert_close(*out, rtol=0, atol=0)
