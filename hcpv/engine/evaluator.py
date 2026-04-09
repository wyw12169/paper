from __future__ import annotations

from typing import Dict

import torch

from hcpv.constants import ID_TO_TYPE
from hcpv.engine.metrics import summarize_quality_metrics


class Evaluator:
    def __init__(self, device: torch.device) -> None:
        self.device = device

    @torch.no_grad()
    def evaluate(self, model: torch.nn.Module, loader) -> Dict[str, float]:
        model.eval()
        quality_targets = []
        quality_preds = []
        align_targets = []
        align_preds = []
        counterfactual_acc = []
        routing_entropy = []
        routing_centroid = []
        type_margins: Dict[str, list] = {name: [] for name in ID_TO_TYPE.values()}

        for batch in loader:
            batch = self._to_device(batch)
            outputs = model(batch)
            quality_targets.extend(batch["mos_quality"].cpu().tolist())
            quality_preds.extend(outputs["q_per"].squeeze(-1).cpu().tolist())
            align_targets.extend(batch["mos_align"].cpu().tolist())
            align_preds.extend(outputs["q_sem"].squeeze(-1).cpu().tolist())
            mask = batch["elem_mask"] > 0
            if outputs["layer_margins"].numel() > 0:
                margin = outputs["layer_margins"]
                weights = outputs["layer_weights"]
                counterfactual_acc.extend((margin[mask] > 0).float().cpu().tolist())
                entropy = -(weights.clamp_min(1e-6) * weights.clamp_min(1e-6).log()).sum(dim=-1)
                routing_entropy.extend(entropy[mask].cpu().tolist())
                layer_ids = torch.arange(1, weights.size(-1) + 1, device=weights.device, dtype=weights.dtype)
                centroid = (weights * layer_ids.view(1, 1, -1)).sum(dim=-1)
                routing_centroid.extend(centroid[mask].cpu().tolist())
                elem_scores = outputs["elem_scores"]
                type_ids = batch["type_ids"]
                for type_id, type_name in ID_TO_TYPE.items():
                    type_mask = mask & (type_ids == type_id)
                    if type_mask.any():
                        type_margins[type_name].extend(elem_scores[type_mask].cpu().tolist())

        metrics = {}
        metrics.update({f"quality_{k}": v for k, v in summarize_quality_metrics(quality_targets, quality_preds).items()})
        metrics.update({f"align_{k}": v for k, v in summarize_quality_metrics(align_targets, align_preds).items()})
        metrics["counterfactual_accuracy"] = (
            float(sum(counterfactual_acc) / max(len(counterfactual_acc), 1)) if counterfactual_acc else 0.0
        )
        metrics["routing_entropy"] = float(sum(routing_entropy) / max(len(routing_entropy), 1)) if routing_entropy else 0.0
        metrics["routing_centroid"] = float(sum(routing_centroid) / max(len(routing_centroid), 1)) if routing_centroid else 0.0
        for type_name, values in type_margins.items():
            metrics[f"type_margin_{type_name}"] = float(sum(values) / len(values)) if values else 0.0
        metrics["score"] = (
            metrics["quality_srcc"] + metrics["quality_plcc"] + metrics["align_srcc"] + metrics["align_plcc"]
        ) / 4.0
        return metrics

    def _to_device(self, batch: Dict):
        moved = {}
        for key, value in batch.items():
            moved[key] = value.to(self.device) if isinstance(value, torch.Tensor) else value
        return moved
