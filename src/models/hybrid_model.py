"""Module 11 & 12: Hybrid SER model with per-branch LayerNorm fusion and FC classifier."""

import torch
import torch.nn as nn

from src.config import DROPOUT, GLOBAL_DIM, NUM_CLASSES, TEMPORAL_DIM
from src.models.branch1 import SpectralBranch
from src.models.branch2 import AcousticBranch

MODEL_CONFIGS = {
    "cnn": ("cnn", None),
    "cnn_bilstm": ("cnn_bilstm", None),
    "cnn_bilstm_attention": ("cnn_bilstm_attention", None),
    "bilstm_mlp": (None, "bilstm_mlp"),
    "hybrid_mlp": ("cnn_bilstm_attention", "mlp"),
    "hybrid_bilstm": ("cnn_bilstm_attention", "bilstm"),
    "hybrid_full": ("cnn_bilstm_attention", "bilstm_mlp"),
}


class HybridSER(nn.Module):
    """Unified SER architecture covering all 7 comparison/ablation models."""

    def __init__(
        self,
        model_type: str = "hybrid_full",
        num_classes: int = NUM_CLASSES,
        temporal_dim: int = TEMPORAL_DIM,
        global_dim: int = GLOBAL_DIM,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        if model_type not in MODEL_CONFIGS:
            raise ValueError(f"Unsupported model_type '{model_type}'. Choose from {list(MODEL_CONFIGS)}")

        b1_var, b2_var = MODEL_CONFIGS[model_type]
        self.model_type = model_type

        self.branch1 = SpectralBranch(variant=b1_var, dropout=dropout) if b1_var else None
        self.branch2 = (
            AcousticBranch(
                variant=b2_var,
                temporal_dim=temporal_dim,
                global_dim=global_dim,
                dropout=dropout,
            )
            if b2_var
            else None
        )

        self.norm1 = nn.LayerNorm(self.branch1.output_dim) if self.branch1 else None
        self.norm2 = nn.LayerNorm(self.branch2.output_dim) if self.branch2 else None

        fusion_dim = (self.branch1.output_dim if self.branch1 else 0) + (
            self.branch2.output_dim if self.branch2 else 0
        )

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(
        self,
        mel: torch.Tensor,
        temporal: torch.Tensor,
        global_feat: torch.Tensor,
        lengths: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        feats = []
        if self.branch1 is not None:
            z1 = self.norm1(self.branch1(mel, lengths, mask))
            feats.append(z1)
        if self.branch2 is not None:
            z2 = self.norm2(self.branch2(temporal, global_feat, lengths, mask))
            feats.append(z2)
        fusion = torch.cat(feats, dim=1) if len(feats) > 1 else feats[0]
        return self.classifier(fusion)
