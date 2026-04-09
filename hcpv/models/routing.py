from __future__ import annotations

import torch
import torch.nn as nn


class LayerRouter(nn.Module):
    def __init__(self, model_dim: int, num_types: int, type_embed_dim: int) -> None:
        super().__init__()
        self.type_embed = nn.Embedding(num_types, type_embed_dim)
        input_dim = model_dim + model_dim + 1 + type_embed_dim + 1
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, pooled_features, pos_text_features, margins, type_ids, elem_conf):
        type_embed = self.type_embed(type_ids)
        pos = pos_text_features.unsqueeze(2).expand_as(pooled_features)
        type_feat = type_embed.unsqueeze(2).expand(-1, -1, pooled_features.size(2), -1)
        margin_feat = margins.unsqueeze(-1)
        conf_feat = elem_conf.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, pooled_features.size(2), 1)
        route_input = torch.cat([pooled_features, pos, margin_feat, type_feat, conf_feat], dim=-1)
        logits = self.mlp(route_input).squeeze(-1)
        return logits.softmax(dim=-1)
