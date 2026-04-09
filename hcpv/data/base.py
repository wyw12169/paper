from __future__ import annotations

from typing import Callable, Iterable, List

import torch


def tokenize_texts(tokenizer: Callable[[Iterable[str]], torch.Tensor], texts: List[str]) -> torch.Tensor:
    try:
        tokens = tokenizer(texts)
    except TypeError:
        tokens = torch.cat([tokenizer(text) for text in texts], dim=0)
    if tokens.dim() == 1:
        tokens = tokens.unsqueeze(0)
    return tokens
