from __future__ import annotations

import math

import torch
import torch.nn as nn


class ElementAwarePooling(nn.Module):
    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.query_proj = nn.Linear(embed_dim, embed_dim)
        self.fuse = nn.Sequential(
            nn.Linear(embed_dim * 4, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, layer_features, pos_text_features):
        query = self.query_proj(pos_text_features)
        pooled_layers = []
        for features in layer_features:
            cls_token = features[:, :1, :]
            patches = features[:, 1:, :]
            attn_logits = torch.einsum("bmd,bnd->bmn", query, patches) / math.sqrt(features.size(-1))
            attn = attn_logits.softmax(dim=-1)
            local = torch.einsum("bmn,bnd->bmd", attn, patches)
            cls = cls_token.expand(-1, local.size(1), -1)
            fused = torch.cat([local, cls, local - cls, local * cls], dim=-1)
            pooled_layers.append(self.fuse(fused))
        return torch.stack(pooled_layers, dim=2)
