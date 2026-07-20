"""LSTM model for sequence modeling."""
from __future__ import annotations
from typing import Optional

import torch
import torch.nn as nn


class LSTMModelDeb(nn.Module):
    """A configurable LSTMModel which is a sequence on regression / classification.

    Args:
        input_dim:  Number of features per time step.
        hidden_dim: Hidden state size of the LSTM.
        num_layers: Number of stacked LSTM layers.
        output_dim: Dimension of the model output.
        dropout:    Dropout applied between LSTM layers (and on output).
        bidirectional: If True, uses a bidirectional LSTM.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        output_dim: int = 1,
        dropout: float = 0.1,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_factor = 2 if bidirectional else 1
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * out_factor, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_dim)
        out, _ = self.lstm(x)            # (batch, seq_len, hidden*dir)
        last = out[:, -1, :]             # take last time step
        last = self.dropout(last)
        return self.fc(last)             # (batch, output_dim)