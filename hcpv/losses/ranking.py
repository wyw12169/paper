from __future__ import annotations

import torch


def pairwise_ranking_loss(pred: torch.Tensor, target: torch.Tensor, enabled: bool = False) -> torch.Tensor:
    if not enabled or pred.numel() < 2:
        return pred.new_tensor(0.0)
    pred_diff = pred.unsqueeze(1) - pred.unsqueeze(0)
    target_diff = target.unsqueeze(1) - target.unsqueeze(0)
    signs = torch.sign(target_diff)
    triu = torch.triu_indices(pred.size(0), pred.size(0), offset=1)
    logits = -(signs[triu[0], triu[1]] * pred_diff[triu[0], triu[1]])
    return torch.log1p(torch.exp(logits)).mean()
