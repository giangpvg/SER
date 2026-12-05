"""Upgraded Hybrid SER combining Multi-layer WavLM Branch + Acoustic BiLSTM-MLP Branch."""

import torch
import torch.nn as nn

from src.config import DROPOUT, GLOBAL_DIM, NUM_CLASSES, SSL_HIDDEN_DIM, SSL_LAYERS, TEMPORAL_DIM
from src.models.branch2 import AcousticBranch
from src.models.ssl_branch import WavLMBranch


class HybridSSLSER(nn.Module):
    """Hybrid Speech Emotion Recognition using WavLM representations + Acoustic Prosody."""

    def __init__(
        self,
        variant: str = "hybrid_ssl",
        num_classes: int = NUM_CLASSES,
        num_ssl_layers: int = len(SSL_LAYERS),
        ssl_dim: int = SSL_HIDDEN_DIM,
        temporal_dim: int = TEMPORAL_DIM,
        global_dim: int = GLOBAL_DIM,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        if variant not in {"ssl_only", "hybrid_ssl"}:
            raise ValueError(f"Unknown SSL variant: {variant}")
        self.variant = variant

        self.branch1 = WavLMBranch(
            num_layers=num_ssl_layers,
            ssl_dim=ssl_dim,
            proj_dim=256,
            dropout=dropout,
        )
        self.norm1 = nn.LayerNorm(self.branch1.output_dim)

        if variant == "hybrid_ssl":
            self.branch2 = AcousticBranch(
                variant="bilstm_mlp",
                temporal_dim=temporal_dim,
                global_dim=global_dim,
                dropout=dropout,
            )
            self.norm2 = nn.LayerNorm(self.branch2.output_dim)
            fusion_dim = self.branch1.output_dim + self.branch2.output_dim
        else:
            self.branch2 = None
            self.norm2 = None
            fusion_dim = self.branch1.output_dim

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, num_classes),
        )

    def forward(
        self,
        ssl_feat: torch.Tensor,
        ssl_lengths: torch.Tensor,
        ssl_mask: torch.Tensor,
        temporal: torch.Tensor,
        global_feat: torch.Tensor,
        temp_lengths: torch.Tensor,
        temp_mask: torch.Tensor,
    ) -> torch.Tensor:
        z1 = self.norm1(self.branch1(ssl_feat, ssl_lengths, ssl_mask))
        if self.branch2 is not None:
            z2 = self.norm2(self.branch2(temporal, global_feat, temp_lengths, temp_mask))
            fusion = torch.cat([z1, z2], dim=1)
        else:
            fusion = z1
        return self.classifier(fusion)
