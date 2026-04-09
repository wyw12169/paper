from __future__ import annotations

import torch


def masked_l1_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mask = torch.isfinite(target)
    if mask.sum() == 0:
        return pred.new_tensor(0.0)
    return torch.abs(pred[mask] - target[mask]).mean()
