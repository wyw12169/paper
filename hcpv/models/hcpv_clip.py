from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from hcpv.constants import ELEMENT_TYPES
from hcpv.models.backbone import build_backbone
from hcpv.models.counterfactual_verifier import CounterfactualVerifier
from hcpv.models.element_pooling import ElementAwarePooling
from hcpv.models.layer_adapter import LayerAdapter
from hcpv.models.reliability_gate import ReliabilityGate
from hcpv.models.routing import LayerRouter
from hcpv.models.shared_heads import FusionHead, GlobalAlignHead, PerceptualHead, SemanticHead


class HCPVCLIP(nn.Module):
    def __init__(self, config: Dict) -> None:
        super().__init__()
        model_cfg = config["model"]
        self.config = config
        self.current_stage = int(config["training"]["stage"])
        self.backbone = build_backbone(model_cfg)
        self.adapter = LayerAdapter(
            input_dim=model_cfg["vision_width"],
            output_dim=model_cfg["adapter_dim"],
            num_layers=model_cfg["num_visual_layers"],
        )
        self.element_pooling = ElementAwarePooling(model_cfg["adapter_dim"])
        self.verifier = CounterfactualVerifier(model_cfg["text_embed_dim"], model_cfg["adapter_dim"])
        self.router = LayerRouter(model_cfg["adapter_dim"], len(ELEMENT_TYPES), model_cfg["type_embed_dim"])
        self.gate = ReliabilityGate(model_cfg["adapter_dim"], len(ELEMENT_TYPES), model_cfg["type_embed_dim"])
        self.semantic_head = SemanticHead(model_cfg["adapter_dim"])
        self.global_align_head = GlobalAlignHead(model_cfg["image_embed_dim"], model_cfg["dropout"])
        self.perceptual_head = PerceptualHead(
            input_dim=model_cfg["vision_width"],
            embed_dim=model_cfg["image_embed_dim"],
            selected_layers=model_cfg["perceptual_layers"],
        )
        self.fusion_head = FusionHead()

    def set_train_stage(self, stage: int) -> None:
        self.current_stage = int(stage)
        self.backbone.freeze_all()
        if stage >= 3:
            self.backbone.unfreeze_last_n_visual_blocks(self.config["training"]["unfreeze_last_n_blocks_stage3"])

    def _encode_text_batches(self, prompt_tokens, elem_pos_tokens, elem_neg_tokens):
        batch_size, max_elements, token_length = elem_pos_tokens.shape
        _, _, num_negatives, _ = elem_neg_tokens.shape

        prompt_feat = self.backbone.encode_text(prompt_tokens)
        pos_feat = self.backbone.encode_text(elem_pos_tokens.view(batch_size * max_elements, token_length))
        pos_feat = pos_feat.view(batch_size, max_elements, -1)

        neg_feat = self.backbone.encode_text(elem_neg_tokens.view(batch_size * max_elements * num_negatives, token_length))
        neg_feat = neg_feat.view(batch_size, max_elements, num_negatives, -1)
        return prompt_feat, pos_feat, neg_feat

    def _semantic_statistics(self, elem_scores, norm_gates, elem_mask):
        weighted = norm_gates * elem_scores
        valid_scores = elem_scores.masked_fill(elem_mask == 0, float("inf"))
        v_avg = weighted.sum(dim=-1, keepdim=True)
        if self.config.get("ablation", {}).get("use_softmin", True):
            tau = 0.5
            v_min = -tau * torch.logsumexp(-(weighted / tau), dim=-1, keepdim=True)
        else:
            v_min = valid_scores.min(dim=-1, keepdim=True).values
        v_max = valid_scores.masked_fill(elem_mask == 0, float("-inf")).max(dim=-1, keepdim=True).values
        v_std = (elem_scores * elem_mask).std(dim=-1, keepdim=True, unbiased=False)
        return torch.cat([v_avg, v_min, v_max, v_std], dim=-1)

    def _fallback_pool(self, adapted_hidden_states, max_elements):
        pooled_layers = []
        for features in adapted_hidden_states:
            cls = features[:, :1, :].expand(-1, max_elements, -1)
            pooled_layers.append(cls)
        return torch.stack(pooled_layers, dim=2)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        image = batch["image"]
        prompt_tokens = batch["prompt_tokens"]
        elem_pos_tokens = batch["elem_pos_tokens"]
        elem_neg_tokens = batch["elem_neg_tokens"]
        elem_mask = batch["elem_mask"]
        elem_conf = batch["elem_conf"]
        type_ids = batch["type_ids"]

        global_image_feat, hidden_states = self.backbone.encode_image(image)
        prompt_feat = self.backbone.encode_text(prompt_tokens)
        q_align = self.global_align_head(global_image_feat, prompt_feat)
        q_per = self.perceptual_head(hidden_states, global_image_feat)

        if self.current_stage == 1:
            batch_size = image.size(0)
            max_elements = elem_mask.size(1)
            num_layers = len(hidden_states)
            elem_scores = image.new_zeros(batch_size, max_elements)
            elem_gates = image.new_zeros(batch_size, max_elements)
            layer_margins = image.new_zeros(batch_size, max_elements, num_layers)
            layer_weights = image.new_zeros(batch_size, max_elements, num_layers)
            q_sem = q_align
        else:
            _, pos_feat, neg_feat = self._encode_text_batches(prompt_tokens, elem_pos_tokens, elem_neg_tokens)
            adapted_hidden_states = self.adapter(hidden_states)
            if self.config.get("ablation", {}).get("use_patch_pooling", True):
                pooled = self.element_pooling(adapted_hidden_states, pos_feat)
            else:
                pooled = self._fallback_pool(adapted_hidden_states, elem_mask.size(1))
            verifier_out = self.verifier(pooled, pos_feat, neg_feat)
            if self.config.get("ablation", {}).get("use_hard_negatives", True):
                layer_margins = verifier_out["margins"] * elem_mask.unsqueeze(-1)
            else:
                mean_neg = verifier_out["all_neg_scores"].mean(dim=-1)
                layer_margins = (verifier_out["pos_scores"] - mean_neg) * elem_mask.unsqueeze(-1)

            if self.config.get("ablation", {}).get("use_dynamic_routing", True):
                layer_weights = self.router(pooled, verifier_out["pos_proj"], layer_margins, type_ids, elem_conf)
            else:
                layer_weights = torch.full_like(layer_margins, 1.0 / layer_margins.size(-1))
            elem_scores = (layer_weights * layer_margins).sum(dim=-1) * elem_mask

            final_element_features = (layer_weights.unsqueeze(-1) * pooled).sum(dim=2)
            if self.config.get("ablation", {}).get("use_reliability_gate", True):
                elem_gates, norm_gates = self.gate(
                    verifier_out["pos_proj"], elem_scores, layer_margins, type_ids, elem_conf, elem_mask
                )
            else:
                elem_gates = elem_mask
                norm_gates = elem_mask / (elem_mask.sum(dim=-1, keepdim=True) + 1e-6)
            bag_feature = (norm_gates.unsqueeze(-1) * final_element_features).sum(dim=1)
            semantic_stats = self._semantic_statistics(elem_scores, norm_gates, elem_mask)
            q_sem = self.semantic_head(semantic_stats, bag_feature)

        if not self.config.get("ablation", {}).get("use_perceptual_branch", True):
            q_per = torch.zeros_like(q_align)
        q_final = self.fusion_head(q_sem, q_per, q_align)

        return {
            "q_sem": q_sem,
            "q_align": q_align,
            "q_per": q_per,
            "q_final": q_final,
            "elem_scores": elem_scores,
            "elem_gates": elem_gates,
            "layer_margins": layer_margins,
            "layer_weights": layer_weights,
        }
