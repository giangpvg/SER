"""Module 5: Packed Bidirectional LSTM for sequence modeling."""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class SequenceBiLSTM(nn.Module):
    """Bidirectional LSTM supporting variable-length packing."""

    def __init__(self, input_size: int = 128, hidden_size: int = 64, num_layers: int = 1):
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.output_size = hidden_size * 2

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        total_length = x.size(1)
        packed = pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.bilstm(packed)
        out, _ = pad_packed_sequence(
            packed_out, batch_first=True, total_length=total_length
        )
        return out
