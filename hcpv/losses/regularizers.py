from __future__ import annotations

import torch


def gate_regularizer(gates: torch.Tensor, elem_mask: torch.Tensor) -> torch.Tensor:
    denom = elem_mask.sum().clamp_min(1.0)
    return (gates * elem_mask).sum() / denom


def route_entropy_regularizer(layer_weights: torch.Tensor, elem_mask: torch.Tensor) -> torch.Tensor:
    entropy = -(layer_weights.clamp_min(1e-6) * layer_weights.clamp_min(1e-6).log()).sum(dim=-1)
    denom = elem_mask.sum().clamp_min(1.0)
    return (entropy * elem_mask).sum() / denom
