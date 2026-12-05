"""Unified SER models: Multi-Sample Dropout, Manifold Mixup, Frame-level E2V/W2V2-vi/WavLM, and Quad-Branch Meta-Fusion."""

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.config import DROPOUT, GLOBAL_DIM, NUM_CLASSES, SSL_HIDDEN_DIM, TEMPORAL_DIM
from src.models.bilstm import SequenceBiLSTM
from src.models.branch2 import AcousticBranch
from src.models.ssl_branch import AttentiveStatsPooling


class MultiSampleDropoutClassifier(nn.Module):
    """Classifier averaging logits over multiple dropout masks to reduce overfitting."""

    def __init__(self, in_dim: int, hidden_dim: int = 192, num_classes: int = NUM_CLASSES, num_samples: int = 5):
        super().__init__()
        self.dropouts = nn.ModuleList([nn.Dropout(0.35 + 0.05 * (i % 3)) for i in range(num_samples)])
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = sum(self.head(drop(x)) for drop in self.dropouts) / float(len(self.dropouts))
        return logits


class FrameEncoderBranch(nn.Module):
    """Encodes either single-layer (B, T, D) or multi-layer (B, L, T, D) frame sequences."""

    def __init__(
        self,
        in_dim: int,
        num_layers: int = 1,
        proj_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.num_layers = num_layers
        if num_layers > 1:
            self.layer_weights = nn.Parameter(torch.zeros(num_layers))
        else:
            self.layer_weights = None

        self.input_norm = nn.LayerNorm(in_dim)
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, proj_dim),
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

    def forward(self, feat: torch.Tensor, lengths: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.layer_weights is not None:
            # feat: (B, L, T, D)
            w = torch.softmax(self.layer_weights, dim=0).view(1, -1, 1, 1)
            x = torch.sum(feat * w, dim=1)
        else:
            # feat: (B, T, D)
            x = feat

        x = self.input_norm(x)
        x = self.proj(x)
        x = x * mask.unsqueeze(-1).to(x.dtype)

        h = self.bilstm(x, lengths)
        x = x + h

        pooled = self.asp(x, mask=mask)
        return self.out_proj(pooled)


class RegularizedHybridSSL(nn.Module):
    """Unified frame-level SSL (Emotion2Vec / W2V2-vi / WavLM) + Acoustic BiLSTM-MLP with Manifold Mixup."""

    def __init__(
        self,
        ssl_in_dim: int,
        num_ssl_layers: int = 1,
        num_classes: int = NUM_CLASSES,
        temporal_dim: int = TEMPORAL_DIM,
        global_dim: int = GLOBAL_DIM,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.branch1 = FrameEncoderBranch(
            in_dim=ssl_in_dim, num_layers=num_ssl_layers, proj_dim=256, dropout=dropout
        )
        self.branch2 = AcousticBranch(
            variant="bilstm_mlp", temporal_dim=temporal_dim, global_dim=global_dim, dropout=dropout
        )
        self.norm1 = nn.LayerNorm(self.branch1.output_dim)
        self.norm2 = nn.LayerNorm(self.branch2.output_dim)
        self.fusion_dim = self.branch1.output_dim + self.branch2.output_dim  # 416
        self.classifier = MultiSampleDropoutClassifier(self.fusion_dim, hidden_dim=192, num_classes=num_classes)

    def encode_fused(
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
        z2 = self.norm2(self.branch2(temporal, global_feat, temp_lengths, temp_mask))
        return torch.cat([z1, z2], dim=1)

    def forward(
        self,
        ssl_feat: torch.Tensor,
        ssl_lengths: torch.Tensor,
        ssl_mask: torch.Tensor,
        temporal: torch.Tensor,
        global_feat: torch.Tensor,
        temp_lengths: torch.Tensor,
        temp_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        mixup_alpha: float = 0.0,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor, float]]]:
        fused = self.encode_fused(
            ssl_feat, ssl_lengths, ssl_mask, temporal, global_feat, temp_lengths, temp_mask
        )
        if self.training and labels is not None and mixup_alpha > 0.0 and np.random.rand() < 0.5:
            lam = float(np.random.beta(mixup_alpha, mixup_alpha))
            perm = torch.randperm(fused.size(0), device=fused.device)
            mixed = lam * fused + (1.0 - lam) * fused[perm]
            logits = self.classifier(mixed)
            return logits, (labels, labels[perm], lam)

        logits = self.classifier(fused)
        return logits, None


class CrossBranchMetaFusion(nn.Module):
    """Cross-Branch Transformer + Gated Attention fusing embeddings from WavLM, Emotion2Vec, W2V2-vi & Log-Mel."""

    def __init__(self, branch_dims: list[int], d_model: int = 128, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(dim, d_model),
                    nn.LayerNorm(d_model),
                    nn.GELU(),
                    nn.Dropout(0.3),
                )
                for dim in branch_dims
            ]
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.type_emb = nn.Parameter(torch.randn(1, 1 + len(branch_dims), d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=0.3,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2, norm=nn.LayerNorm(d_model))
        self.gate = nn.Sequential(nn.Linear(d_model * len(branch_dims), len(branch_dims)), nn.Softmax(dim=-1))
        self.classifier = MultiSampleDropoutClassifier(d_model * 2, hidden_dim=128, num_classes=num_classes)

    def forward(self, branch_vectors: list[torch.Tensor]) -> torch.Tensor:
        proj_tokens = [proj(vec) for proj, vec in zip(self.projections, branch_vectors)]  # each (B, d)
        bs = proj_tokens[0].size(0)
        cls = self.cls_token.expand(bs, -1, -1)
        seq = torch.cat([cls] + [t.unsqueeze(1) for t in proj_tokens], dim=1) + self.type_emb
        enc = self.transformer(seq)
        cls_out = enc[:, 0]

        # Gated weighted average of refined branch tokens
        refined = enc[:, 1:]  # (B, K, d)
        weights = self.gate(refined.reshape(bs, -1)).unsqueeze(-1)  # (B, K, 1)
        gated_out = torch.sum(refined * weights, dim=1)

        return self.classifier(torch.cat([cls_out, gated_out], dim=1))
