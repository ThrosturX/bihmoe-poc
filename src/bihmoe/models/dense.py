from __future__ import annotations
import torch
import torch.nn as nn
from .blocks import DenseFFN, TransformerBlock

class DenseModel(nn.Module):
    """
    Dense baseline with two head modes:
      - head_mode="lm": returns (B,T,V)
      - head_mode="cls": returns (B,V) via pooling

    pool options:
      - "mean": mean over sequence
      - "first": first token
      - "last": last non-pad token (query-aware when query appended at end)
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
        pool: str = "mean",
        pad_id: int = 0,
    ):
        super().__init__()
        assert head_mode in ("lm", "cls")
        assert pool in ("mean", "first", "last")
        self.head_mode = head_mode
        self.pool = pool
        self.pad_id = int(pad_id)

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
        elif self.pool == "mean":
            h = x.mean(dim=1)    # (B,D)
        else:
            # last non-pad token per batch element
            # lengths: count of non-pad tokens; clamp to at least 1
            nonpad = (input_ids != self.pad_id).to(torch.long)
            lengths = nonpad.sum(dim=1).clamp_min(1) - 1  # (B,)
            idx = lengths.view(-1, 1, 1).expand(-1, 1, x.size(-1))  # (B,1,D)
            h = x.gather(dim=1, index=idx).squeeze(1)  # (B,D)

        return self.head(h)      # (B,V)
