from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _normalize_features(features: torch.Tensor) -> torch.Tensor:
    return F.normalize(features, dim=-1)


class CLIPBackboneWrapper(nn.Module):
    def __init__(self, model: nn.Module, tokenizer: Callable, provider: str) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.provider = provider
        self._visual_hidden_states: List[torch.Tensor] = []

    def resolve_visual_blocks(self) -> List[nn.Module]:
        candidates = [
            ("visual", "transformer", "resblocks"),
            ("visual", "trunk", "blocks"),
            ("visual", "blocks"),
        ]
        for path in candidates:
            cursor = self.model
            found = True
            for attr in path:
                if not hasattr(cursor, attr):
                    found = False
                    break
                cursor = getattr(cursor, attr)
            if found:
                return list(cursor)
        raise AttributeError("Unable to resolve visual transformer blocks from backbone.")

    @contextmanager
    def capture_visual_hidden_states(self) -> List[torch.Tensor]:
        states: List[torch.Tensor] = []
        hooks = []

        def _hook(_module: nn.Module, _inputs, outputs):
            hidden = outputs[0] if isinstance(outputs, tuple) else outputs
            if hidden.dim() == 3 and hidden.shape[0] > hidden.shape[1]:
                hidden = hidden.transpose(0, 1)
            states.append(hidden)

        for block in self.resolve_visual_blocks():
            hooks.append(block.register_forward_hook(_hook))
        try:
            yield states
        finally:
            for hook in hooks:
                hook.remove()

    def encode_image(self, image: torch.Tensor) -> tuple[torch.Tensor, List[torch.Tensor]]:
        with self.capture_visual_hidden_states() as states:
            image_features = self.model.encode_image(image)
        return _normalize_features(image_features), states

    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        text_features = self.model.encode_text(tokens)
        return _normalize_features(text_features)

    def freeze_all(self) -> None:
        for param in self.model.parameters():
            param.requires_grad = False

    def unfreeze_all(self) -> None:
        for param in self.model.parameters():
            param.requires_grad = True

    def unfreeze_last_n_visual_blocks(self, num_blocks: int) -> None:
        blocks = self.resolve_visual_blocks()
        for block in blocks[-num_blocks:]:
            for param in block.parameters():
                param.requires_grad = True


def build_backbone(config: dict) -> CLIPBackboneWrapper:
    provider = config["provider"]
    model_name = config["name"]
    pretrained = config.get("pretrained")

    if provider == "open_clip":
        try:
            import open_clip

            model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
            tokenizer = open_clip.get_tokenizer(model_name)
            return CLIPBackboneWrapper(model, tokenizer, provider="open_clip")
        except Exception:
            fallback = config.get("fallback_provider")
            if fallback != "clip":
                raise

    import clip

    fallback_name = config.get("fallback_name", model_name)
    model, _ = clip.load(fallback_name, device="cpu", jit=False)
    return CLIPBackboneWrapper(model, clip.tokenize, provider="clip")
