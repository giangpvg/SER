"""Upgraded Branch 1: Multi-layer WavLM representation + BiLSTM + Attentive Statistics Pooling."""

from typing import Optional

import torch
import torch.nn as nn

from src.config import SSL_HIDDEN_DIM, SSL_LAYERS
from src.models.bilstm import SequenceBiLSTM


class AttentiveStatsPooling(nn.Module):
    """Attention-weighted mean and standard deviation pooling over valid frames."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, T, D)
        scores = self.attn(x).squeeze(-1)  # (B, T)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)  # (B, T, 1)

        mean = torch.sum(x * weights, dim=1)  # (B, D)
        var = torch.sum(((x - mean.unsqueeze(1)) ** 2) * weights, dim=1)
        std = torch.sqrt(var.clamp(min=1e-6))  # (B, D)
        return torch.cat([mean, std], dim=1)   # (B, 2*D)


class WavLMBranch(nn.Module):
    """Learnable weighted-layer sum of WavLM hidden states -> Residual BiLSTM -> Attentive Stats Pooling."""

    def __init__(
        self,
        num_layers: int = len(SSL_LAYERS),
        ssl_dim: int = SSL_HIDDEN_DIM,
        proj_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))
        self.input_norm = nn.LayerNorm(ssl_dim)
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(ssl_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.bilstm = SequenceBiLSTM(input_size=proj_dim, hidden_size=proj_dim // 2)
        self.asp = AttentiveStatsPooling(proj_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(proj_dim * 2, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.output_dim = proj_dim

    def forward(
        self,
        ssl_feat: torch.Tensor,
        ssl_lengths: torch.Tensor,
        ssl_mask: torch.Tensor,
    ) -> torch.Tensor:
        # ssl_feat: (B, L, T_ssl, 768)
        w = torch.softmax(self.layer_weights, dim=0).view(1, -1, 1, 1)
        x = torch.sum(ssl_feat * w, dim=1)  # (B, T_ssl, 768)
        x = self.input_norm(x)
        x = self.proj(x)                    # (B, T_ssl, 256)
        x = x * ssl_mask.unsqueeze(-1).to(x.dtype)

        h = self.bilstm(x, ssl_lengths)     # (B, T_ssl, 256)
        x = x + h                           # Residual temporal refinement

        pooled = self.asp(x, mask=ssl_mask) # (B, 512)
        return self.out_proj(pooled)        # (B, 256)
