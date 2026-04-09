import torch

from hcpv.losses.counterfactual import counterfactual_margin_loss


def test_counterfactual_margin_loss_returns_scalar():
    scores = torch.tensor([[0.2, 0.1]])
    mask = torch.tensor([[1.0, 1.0]])
    loss = counterfactual_margin_loss(scores, mask, 0.1)
    assert loss.dim() == 0
