from __future__ import annotations
import torch
import torch.nn as nn
from .blocks import DenseFFN, TransformerBlock

class DenseModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, DenseFFN(d_model, d_ff, dropout=dropout), dropout=dropout)
            for _ in range(n_layers)
        ])
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok(input_ids)  # (B,T,D)
        for b in self.blocks:
            x = b(x)
        x = self.ln(x)
        return self.head(x)      # (B,T,V)
