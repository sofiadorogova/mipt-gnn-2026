"""Offline regression tests. Synthetic graph, temporary paths only."""

from unittest import TestCase

import torch

from v3.pretrain import Reconstruction


class TestV3(TestCase):
    def test_masks(self):
        net = Reconstruction([2, 3]).eval()
        xs = [torch.randn(2, w) for w in (2, 3)]
        masks = [torch.zeros_like(x, dtype=torch.bool) for x in xs]
        loss, _ = net(xs, masks)
        self.assertEqual(loss.item(), 0)
        masks[1][1, 1] = True
        loss, n = net(xs, masks)
        self.assertEqual(n.item(), 1)
        loss.backward()
        self.assertEqual(net.decoders[0].weight.grad.abs().sum().item(), 0)
        self.assertEqual(net.decoders[1].weight.grad[[0, 2]].abs().sum().item(), 0)
        self.assertGreater(net.decoders[1].weight.grad[1].abs().sum().item(), 0)
        x = torch.zeros((2, 4))
        x[1, 0] = 1
        x[0, -1] = 42
        y = net.encoder(x)
        x[0, -1] = -42
        torch.testing.assert_close(net.encoder(x), y)

    def test_attention(self):
        from v3.model import masked_attention

        logits = torch.randn(2, 3, 4)
        mask = torch.tensor([[False] * 3, [True, False, True]])
        weights = masked_attention(logits, mask)
        self.assertTrue((weights[~mask] == 0).all())
        torch.testing.assert_close(weights[1].sum(0), torch.ones(4))
