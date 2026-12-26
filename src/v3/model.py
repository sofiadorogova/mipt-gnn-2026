import torch
from torch import nn

from onehop import pool

from .encoder import NodeEncoder


def masked_attention(logits, mask):
    valid = mask.unsqueeze(-1)
    # Softmax over finite sentinels for empty rows, then explicitly zero padding.
    return (
        logits.float()
        .masked_fill(~valid, torch.finfo(torch.float32).min)
        .softmax(1)
        .masked_fill(~valid, 0)
    )


class OneHopMMoE(nn.Module):
    def __init__(self, widths):
        super().__init__()
        self.encoder = NodeEncoder(widths)
        self.edge = nn.Sequential(
            nn.Linear(44, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.GELU(),
        )
        self.direction = nn.Embedding(2, 8)
        self.task = nn.Embedding(4, 16)
        self.message = nn.Sequential(
            nn.Linear(4 * 128 + 32 + 8, 192),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(192, 128),
        )
        self.query = nn.Linear(144, 128)
        self.key = nn.Linear(160, 128)
        self.value = nn.Linear(128, 128)
        self.bias = nn.Linear(32, 4)
        self.reduce = nn.ModuleList(nn.Linear(128, 48, bias=False) for _ in range(3))
        self.fusion = nn.Sequential(
            nn.Linear(128 + 2 * 145 + 16, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(192, 128),
            nn.GELU(),
        )
        self.experts = nn.ModuleList(
            nn.Sequential(
                nn.Linear(128, 96),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(96, 64),
                nn.GELU(),
            )
            for _ in range(4)
        )
        self.gates = nn.ModuleList(
            nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 4), nn.Softmax(-1))
            for _ in range(4)
        )
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Dropout(0.2), nn.Linear(32, 1))
            for _ in range(4)
        )

    def aggregate(self, query, key, value, bias, msg, mask):
        logits = (query * key).float().sum(-1) * (32**-0.5) + bias.float()
        w = masked_attention(logits, mask)
        attention = (w.unsqueeze(-1) * value).sum(1).flatten(1)
        mean, maximum = pool(msg.float(), mask.unsqueeze(-1))
        reduced = [layer(x) for layer, x in zip(self.reduce, (attention, mean, maximum))]
        return torch.cat([*reduced, mask.sum(1, keepdim=True).float().log1p()], -1)

    def forward(self, graph, batch):
        features, roots, directions = graph
        index, task_id = batch.unbind(1)
        task = self.task(task_id)
        sizes = [a.size(1) for a, _, _ in directions]
        # Batch the heavy GEMMs together, split before each directional softmax.
        ids = torch.cat([roots[index, None], *[a[index] for a, _, _ in directions]], 1)
        h = self.encoder(features[ids])
        root, other = h[:, 0], h[:, 1:]
        center = root[:, None].expand_as(other)
        edge = self.edge(torch.cat([e[index] for _, e, _ in directions], 1))
        d = torch.cat([self.direction.weight[k].expand(n, -1) for k, n in enumerate(sizes)])
        msg = self.message(
            torch.cat(
                [
                    center,
                    other,
                    center * other,
                    (center - other).abs(),
                    edge,
                    d.expand(len(index), -1, -1).to(edge.dtype),
                ],
                -1,
            )
        )
        q = self.query(torch.cat([root, task], -1)).reshape(-1, 1, 4, 32)
        key = self.key(torch.cat([other, edge], -1)).unflatten(-1, (4, 32))
        value = self.value(msg).unflatten(-1, (4, 32))
        parts = [x.split(sizes, 1) for x in (key, value, self.bias(edge), msg)]
        pooled = [
            self.aggregate(q, *xs, mask[index]) for xs, (_, _, mask) in zip(zip(*parts), directions)
        ]
        x = root + self.fusion(torch.cat([root, *pooled, task], -1))
        experts = torch.stack([expert(x) for expert in self.experts], 1)
        # Only the small gates/heads run densely. Each pair has just one query.
        rows = torch.arange(len(x), device=x.device)
        weights = torch.stack([g(x) for g in self.gates], 1)[rows, task_id]
        mix = (experts * weights.unsqueeze(-1)).sum(1)
        return torch.cat([head(mix) for head in self.heads], 1)[rows, task_id].float()
