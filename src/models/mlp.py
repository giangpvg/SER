"""Module 10: Global acoustic & prosodic MLP."""

import torch
import torch.nn as nn


class GlobalMLP(nn.Module):
    """MLP encoding 12D utterance-level acoustic/prosodic vector into 32D embedding."""

    def __init__(self, input_dim: int = 12, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.output_dim = 32

    def forward(self, global_feat: torch.Tensor) -> torch.Tensor:
        return self.net(global_feat)
