"""Module 6: Additive Attention pooling over valid frames."""

from typing import Optional, Tuple

import torch
import torch.nn as nn


class Attention(nn.Module):
    """Masked additive attention producing fixed-size context vector."""

    def __init__(self, hidden_size: int = 128):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.score(x).squeeze(-1)  # (B, T)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(x * weights.unsqueeze(-1), dim=1)
        return context, weights
