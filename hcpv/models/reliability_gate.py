from __future__ import annotations

import torch
import torch.nn as nn


class ReliabilityGate(nn.Module):
    def __init__(self, model_dim: int, num_types: int, type_embed_dim: int) -> None:
        super().__init__()
        self.type_embed = nn.Embedding(num_types, type_embed_dim)
        input_dim = model_dim + 1 + 3 + 1 + type_embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, pos_text_features, elem_scores, layer_margins, type_ids, elem_conf, elem_mask):
        margin_max = layer_margins.max(dim=-1).values
        margin_mean = layer_margins.mean(dim=-1)
        margin_std = layer_margins.std(dim=-1, unbiased=False)
        type_feat = self.type_embed(type_ids)
        gate_input = torch.cat(
            [
                pos_text_features,
                elem_scores.unsqueeze(-1),
                margin_max.unsqueeze(-1),
                margin_mean.unsqueeze(-1),
                margin_std.unsqueeze(-1),
                elem_conf.unsqueeze(-1),
                type_feat,
            ],
            dim=-1,
        )
        raw_gates = torch.sigmoid(self.mlp(gate_input).squeeze(-1)) * elem_mask
        norm_gates = raw_gates / (raw_gates.sum(dim=-1, keepdim=True) + 1e-6)
        return raw_gates, norm_gates
