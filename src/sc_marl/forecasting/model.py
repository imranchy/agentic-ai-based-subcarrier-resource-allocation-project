# src/sc_marl/forecasting/model.py
from __future__ import annotations
import torch
import torch.nn as nn


class SmallLSTM(nn.Module):
    """
    Small LSTM forecaster.

    Input: (batch, K, F) where F = S*C features
    Output: (batch, F) predicting next-step offered (normalized)
    """

    def __init__(self, input_size: int, hidden_size: int = 128, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, input_size),
        )

    def forward(self, x):
        # x: (batch, K, F)
        out, _ = self.lstm(x)  # out: (batch, K, hidden)
        last = out[:, -1, :]   # (batch, hidden)
        return self.head(last)  # (batch, F)