"""Additional message passing layers and training configurations."""

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch_geometric.nn import GATv2Conv
from torch_geometric.nn.aggr import DegreeScalerAggregation


@dataclass(frozen=True)
class ModelOptions:
    hidden: int = 64
    heads: int = 2
    edge_width: int = 16
    dropout: float = 0.4
    attention_dropout: float = 0.2
    edge_dropout: float = 0.1
    lr: float = 0.0005
    weight_decay: float = 0.001
    smoothing: float = 0.01
    pooling: bool = True
    jumping: bool = False
    task_heads: bool = False

    @property
    def suffix(self):
        changes = [
            f"{key}={value}"
            for key, value in asdict(self).items()
            if value != getattr(ModelOptions(), key)
        ]
        return f"[{','.join(changes)}]" if changes else ""


class PNALayer(nn.Module):
    """PNA messages for the sampler's source and destination prefixes."""

    def __init__(self, options, degree_histogram):
        super().__init__()
        width = options.hidden
        self.message = nn.Linear(2 * width + options.edge_width, width)
        self.aggregation = DegreeScalerAggregation(
            ["mean", "min", "max", "std"],
            ["identity", "amplification", "attenuation"],
            degree_histogram,
        )
        self.update = nn.Linear(13 * width, width)
        self.dropout = nn.Dropout(options.dropout)
        self.norm = nn.LayerNorm(width)

    def forward(self, x, index, relations, edge, size):
        src, dst = index
        message = self.message(torch.cat((x[src], x[dst], edge), dim=1)).relu()
        pooled = self.aggregation(message, index=dst, dim_size=size)
        root = x[:size]
        update = self.update(torch.cat((root, pooled), dim=1)).relu()
        return self.norm(root + self.dropout(update))


class GATv2Layer(nn.Module):
    def __init__(self, options):
        super().__init__()
        width = options.hidden
        self.conv = GATv2Conv(
            (width, width),
            width // options.heads,
            heads=options.heads,
            dropout=options.attention_dropout,
            edge_dim=options.edge_width,
            add_self_loops=False,
        )
        self.dropout = nn.Dropout(options.dropout)
        self.norm = nn.LayerNorm(width)

    def forward(self, x, index, relations, edge, size):
        root = x[:size]
        return self.norm(root + self.dropout(self.conv((x, root), index, edge)))
