"""Branch 2: Acoustic & Prosodic modeling (Temporal BiLSTM + Global MLP)."""

import torch
import torch.nn as nn

from src.config import GLOBAL_DIM, TEMPORAL_DIM
from src.models.bilstm import SequenceBiLSTM
from src.models.branch1 import masked_mean_pool
from src.models.mlp import GlobalMLP


class AcousticBranch(nn.Module):
    """Branch 2 supporting variants: bilstm_mlp (160D), bilstm (128D), mlp (32D or 64D with temporal stats)."""

    def __init__(
        self,
        variant: str = "bilstm_mlp",
        temporal_dim: int = TEMPORAL_DIM,
        global_dim: int = GLOBAL_DIM,
        dropout: float = 0.3,
    ):
        super().__init__()
        if variant not in {"bilstm_mlp", "bilstm", "mlp"}:
            raise ValueError(f"Unknown Branch 2 variant: {variant}")
        self.variant = variant
        self.use_bilstm = variant in {"bilstm_mlp", "bilstm"}
        self.use_mlp = variant in {"bilstm_mlp", "mlp"}

        if self.use_bilstm:
            self.temporal_bilstm = SequenceBiLSTM(input_size=temporal_dim, hidden_size=64)
            self.temp_dropout = nn.Dropout(dropout)

        if self.use_mlp:
            # For standalone 'mlp' comparison (Model 5), also ingest masked mean/std of 9 continuous temporal features
            mlp_in = global_dim + (18 if variant == "mlp" else 0)
            self.global_mlp = GlobalMLP(input_dim=mlp_in, dropout=dropout)

        if variant == "bilstm_mlp":
            self.output_dim = 160
        elif variant == "bilstm":
            self.output_dim = 128
        else:
            self.output_dim = 32

    def _compute_temporal_stats(self, temporal: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Summarize first 9 continuous features over valid frames for fair Model 5 comparison
        cont = temporal[:, :, :9]
        m = mask.unsqueeze(-1).to(cont.dtype)
        denom = m.sum(dim=1).clamp(min=1.0)
        mean = (cont * m).sum(dim=1) / denom
        var = (((cont - mean.unsqueeze(1)) ** 2) * m).sum(dim=1) / denom
        std = torch.sqrt(var.clamp(min=1e-8))
        return torch.cat([mean, std], dim=1)

    def forward(
        self,
        temporal: torch.Tensor,
        global_feat: torch.Tensor,
        lengths: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        parts = []
        if self.use_bilstm:
            h = self.temporal_bilstm(temporal, lengths)
            z_temp = self.temp_dropout(masked_mean_pool(h, mask))
            parts.append(z_temp)
        if self.use_mlp:
            mlp_in = (
                torch.cat([global_feat, self._compute_temporal_stats(temporal, mask)], dim=1)
                if self.variant == "mlp"
                else global_feat
            )
            z_glob = self.global_mlp(mlp_in)
            parts.append(z_glob)
        return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
