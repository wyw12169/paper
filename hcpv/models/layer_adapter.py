from __future__ import annotations

import torch.nn as nn


class LayerAdapter(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, num_layers: int) -> None:
        super().__init__()
        self.adapters = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(input_dim),
                    nn.Linear(input_dim, output_dim),
                    nn.GELU(),
                    nn.Linear(output_dim, output_dim),
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, hidden_states):
        return [adapter(hidden_state) for adapter, hidden_state in zip(self.adapters, hidden_states)]
