from __future__ import annotations
import torch
import torch.nn as nn
from .blocks import DenseFFN, TransformerBlock

class DenseModel(nn.Module):
    """
    Dense baseline with two head modes:
      - head_mode="lm": returns (B,T,V)
      - head_mode="cls": returns (B,V) via pooling over sequence
    """
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        dropout: float = 0.0,
        head_mode: str = "cls",
        pool: str = "mean",  # "mean" or "first"
    ):
        super().__init__()
        assert head_mode in ("lm", "cls")
        assert pool in ("mean", "first")
        self.head_mode = head_mode
        self.pool = pool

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

        if self.head_mode == "lm":
            return self.head(x)  # (B,T,V)

        # CLS mode
        if self.pool == "first":
            h = x[:, 0, :]       # (B,D)
        else:
            h = x.mean(dim=1)    # (B,D)
        return self.head(h)      # (B,V)
