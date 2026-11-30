"""Branch 1: Spectral modeling (CNN, CNN-BiLSTM, or CNN-BiLSTM-Attention)."""

import torch
import torch.nn as nn

from src.models.attention import Attention
from src.models.bilstm import SequenceBiLSTM
from src.models.cnn import SpectralCNN


def masked_mean_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(x.dtype)
    denom = m.sum(dim=1).clamp(min=1.0)
    return (x * m).sum(dim=1) / denom


class SpectralBranch(nn.Module):
    """Branch 1 supporting ablation variants: cnn, cnn_bilstm, cnn_bilstm_attention."""

    def __init__(self, variant: str = "cnn_bilstm_attention", dropout: float = 0.3):
        super().__init__()
        if variant not in {"cnn", "cnn_bilstm", "cnn_bilstm_attention"}:
            raise ValueError(f"Unknown Branch 1 variant: {variant}")
        self.variant = variant
        self.cnn = SpectralCNN(out_dim=128)
        self.bilstm = SequenceBiLSTM(input_size=128, hidden_size=64) if "bilstm" in variant else None
        self.attention = Attention(hidden_size=128) if "attention" in variant else None
        self.dropout = nn.Dropout(dropout)
        self.output_dim = 128

    def forward(
        self,
        mel: torch.Tensor,
        lengths: torch.Tensor,
        mask: torch.Tensor,
        return_weights: bool = False,
    ):
        x = self.cnn(mel, mask=mask)
        if self.bilstm is not None:
            x = self.bilstm(x, lengths)

        attn_weights = None
        if self.attention is not None:
            z, attn_weights = self.attention(x, mask=mask)
        else:
            z = masked_mean_pool(x, mask)

        z = self.dropout(z)
        if return_weights:
            return z, attn_weights
        return z
