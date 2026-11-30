"""Module 4: Spectral CNN reducing frequency axis (80 -> 10) while preserving time axis T."""

from typing import Optional

import torch
import torch.nn as nn


class SpectralCNN(nn.Module):
    """3-block 2D CNN with MaxPool(2, 1) and linear projection to 128D per time frame."""

    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),

            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
        )
        # 80 -> 40 -> 20 -> 10 frequency bins; 64 * 10 = 640
        self.proj = nn.Linear(640, out_dim)

    def forward(self, mel: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # mel: (B, 1, 80, T)
        x = self.conv(mel)                 # (B, 64, 10, T)
        x = x.permute(0, 3, 1, 2)          # (B, T, 64, 10)
        x = x.reshape(x.size(0), x.size(1), -1)  # (B, T, 640)
        x = self.proj(x)                   # (B, T, 128)
        if mask is not None:
            # Zero out border leakage induced by 3x3 padding=1 convolutions over padded steps
            x = x * mask.unsqueeze(-1).to(x.dtype)
        return x
