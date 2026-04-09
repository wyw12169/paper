from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F

from hcpv.losses.counterfactual import counterfactual_margin_loss
from hcpv.losses.ranking import pairwise_ranking_loss
from hcpv.losses.regression import masked_l1_loss
from hcpv.losses.regularizers import gate_regularizer, route_entropy_regularizer


def compute_losses(outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], config: Dict) -> Dict[str, torch.Tensor]:
    loss_cfg = config["loss"]
    stage = int(config["training"]["stage"])
    components = {}
    corr_pred = outputs["q_align"].squeeze(-1) if stage == 1 else outputs["q_sem"].squeeze(-1)
    components["corr"] = masked_l1_loss(corr_pred, batch["mos_align"])
    components["qual"] = masked_l1_loss(outputs["q_per"].squeeze(-1), batch["mos_quality"])
    components["all"] = masked_l1_loss(outputs["q_final"].squeeze(-1), batch["mos_all"])
    if stage == 1:
        components["cf"] = outputs["q_final"].new_tensor(0.0)
        components["rank"] = outputs["q_final"].new_tensor(0.0)
        components["gate"] = outputs["q_final"].new_tensor(0.0)
        components["route"] = outputs["q_final"].new_tensor(0.0)
    else:
        components["cf"] = counterfactual_margin_loss(
            outputs["elem_scores"], batch["elem_mask"], loss_cfg["counterfactual_margin"]
        )
        components["rank"] = pairwise_ranking_loss(
            outputs["q_final"].squeeze(-1), batch["mos_quality"], enabled=loss_cfg["enable_rank_loss"]
        )
        components["gate"] = gate_regularizer(outputs["elem_gates"], batch["elem_mask"])
        components["route"] = route_entropy_regularizer(outputs["layer_weights"], batch["elem_mask"])

    total = (
        loss_cfg["lambda_corr"] * components["corr"]
        + loss_cfg["lambda_qual"] * components["qual"]
        + loss_cfg["lambda_all"] * components["all"]
        + loss_cfg["lambda_cf"] * components["cf"]
        + loss_cfg["lambda_rank"] * components["rank"]
        + loss_cfg["lambda_gate"] * components["gate"]
        + loss_cfg["lambda_route"] * components["route"]
    )
    components["total"] = total
    return components
