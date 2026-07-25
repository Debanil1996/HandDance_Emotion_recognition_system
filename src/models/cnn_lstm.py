"""Hybrid CNN-LSTM model: 1D CNN feature extractor followed by LSTM."""
from __future__ import annotations

import torch
import torch.nn as nn


class CNNLSTMModelDeb(nn.Module):
    """1D convolutions for local feature extraction, then LSTM for temporal
    aggregation. Input shape: (batch, sequence_len, (Dimensions input)dim_input).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 1,
        output_dim: int = 1,
        dropout: float = 0.1,
        cnn_channels: tuple[int, ...] = (32, 64),
        kernel_size: int = 3,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        # CNN expects (batch, channels, length) -> swap dims in forward.
        layers = []
        in_ch = input_dim
        for out_ch in cnn_channels:
            layers.append(
                nn.Conv1d(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                )
            )
            layers.append(nn.BatchNorm1d(out_ch))
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool1d(kernel_size=2))
            in_ch = out_ch
        self.cnn = nn.Sequential(*layers)
        self.cnn_out_dim = in_ch

        self.lstm = nn.LSTM(
            input_size=self.cnn_out_dim,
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
        # x: (batch, seq_len, dim_input)
        x = x.transpose(1, 2)           
        x = self.cnn(x)                 
        x = x.transpose(1, 2)           
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        last = self.dropout(last)
        return self.fc(last)