import torch
from torch import nn


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(128),
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 128),
        )

    def forward(self, x):
        return x + self.mlp(x)


class NodeEncoder(nn.Module):
    def __init__(self, widths):
        super().__init__()
        # The second half of each input contains artificial mask indicators.
        self.projections = nn.ModuleList(nn.Linear(2 * w, 128) for w in widths)
        self.shared = nn.Sequential(nn.LayerNorm(128), nn.GELU(), Residual(), Residual())

    def project(self, group, x, mask=None):
        if mask is None:
            mask = torch.zeros_like(x)
        else:
            x = x.masked_fill(mask, 0)
        return self.projections[group](torch.cat((x, mask.to(x.dtype)), -1))

    def forward(self, packed):
        # Features are packed into type-local columns after the type bit.
        p = [
            self.project(k, packed[..., 1 : 1 + layer.in_features // 2])
            for k, layer in enumerate(self.projections)
        ]
        return self.shared(torch.where(packed[..., :1].bool(), p[1], p[0]))
