from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CounterfactualVerifier(nn.Module):
    def __init__(self, input_dim: int, model_dim: int) -> None:
        super().__init__()
        self.text_proj = nn.Linear(input_dim, model_dim)

    def forward(self, element_features, pos_text_features, neg_text_features):
        pos_proj = self.text_proj(pos_text_features)
        neg_proj = self.text_proj(neg_text_features)

        feat = F.normalize(element_features, dim=-1)
        pos = F.normalize(pos_proj, dim=-1)
        neg = F.normalize(neg_proj, dim=-1)

        pos_scores = F.cosine_similarity(feat, pos.unsqueeze(2), dim=-1)
        neg_scores = F.cosine_similarity(feat.unsqueeze(3), neg.unsqueeze(2), dim=-1)
        hardest_neg = neg_scores.max(dim=-1).values
        margins = pos_scores - hardest_neg
        return {
            "pos_proj": pos_proj,
            "neg_proj": neg_proj,
            "pos_scores": pos_scores,
            "neg_scores": hardest_neg,
            "all_neg_scores": neg_scores,
            "margins": margins,
        }
