from __future__ import annotations

import torch
import torch.nn as nn


class SemanticHead(nn.Module):
    def __init__(self, model_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(model_dim + 4, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )

    def forward(self, semantic_stats, bag_feature):
        return self.mlp(torch.cat([semantic_stats, bag_feature], dim=-1))


class GlobalAlignHead(nn.Module):
    def __init__(self, embed_dim: int, dropout: float) -> None:
        super().__init__()
        input_dim = embed_dim * 4 + 1
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, image_feature, prompt_feature):
        cosine = torch.cosine_similarity(image_feature, prompt_feature, dim=-1).unsqueeze(-1)
        feature = torch.cat(
            [
                image_feature,
                prompt_feature,
                (image_feature - prompt_feature).abs(),
                image_feature * prompt_feature,
                cosine,
            ],
            dim=-1,
        )
        return self.mlp(feature)


class PerceptualHead(nn.Module):
    def __init__(self, input_dim: int, embed_dim: int, selected_layers: list[int]) -> None:
        super().__init__()
        self.selected_layers = selected_layers
        self.projections = nn.ModuleList([nn.Conv2d(input_dim, 128, kernel_size=1) for _ in selected_layers])
        cat_channels = 128 * len(selected_layers)
        self.fuse = nn.Sequential(
            nn.Conv2d(cat_channels, cat_channels, kernel_size=3, padding=1, groups=cat_channels),
            nn.Conv2d(cat_channels, 256, kernel_size=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.global_proj = nn.Linear(embed_dim, 128)
        self.head = nn.Sequential(
            nn.Linear(256 + 128, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, hidden_states, global_image_feature):
        fused_maps = []
        for projection, layer_idx in zip(self.projections, self.selected_layers):
            hidden = hidden_states[layer_idx - 1][:, 1:, :]
            batch_size, num_tokens, channels = hidden.shape
            side = int(num_tokens**0.5)
            feature_map = hidden.transpose(1, 2).reshape(batch_size, channels, side, side)
            fused_maps.append(projection(feature_map))
        fused = torch.cat(fused_maps, dim=1)
        local = self.fuse(fused).flatten(1)
        global_feat = self.global_proj(global_image_feature)
        return self.head(torch.cat([local, global_feat], dim=-1))


class FusionHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(3, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    def forward(self, q_sem, q_per, q_align):
        return self.mlp(torch.cat([q_sem, q_per, q_align], dim=-1))
