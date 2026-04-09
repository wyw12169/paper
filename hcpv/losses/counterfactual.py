from __future__ import annotations

import torch
import torch.nn.functional as F


def counterfactual_margin_loss(elem_scores: torch.Tensor, elem_mask: torch.Tensor, margin: float) -> torch.Tensor:
    losses = F.relu(margin - elem_scores) * elem_mask
    denom = elem_mask.sum().clamp_min(1.0)
    return losses.sum() / denom
