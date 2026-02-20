from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class DenseFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class MoEFFN(nn.Module):
    """
    Token-wise top-k routing into E FFN experts.
    Implementation is simple and memory-faithful: compute only experts selected per token.
    """
    def __init__(
        self,
        d_model: int,
        d_ff_expert: int,
        n_experts: int,
        top_k: int = 1,
        dropout: float = 0.0,
        council_mlp: bool = True,
    ):
        super().__init__()
        assert top_k >= 1 and top_k <= n_experts
        self.d_model = d_model
        self.d_ff_expert = d_ff_expert
        self.n_experts = n_experts
        self.top_k = top_k

        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([DenseFFN(d_model, d_ff_expert, dropout=dropout) for _ in range(n_experts)])

        # Minimal "expert reconciliation": post-mixture refinement
        self.council = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        ) if council_mlp else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, D)
        returns: (B, T, D)
        """
        B, T, D = x.shape
        BT = B * T
        x_flat = x.reshape(BT, D)

        logits = self.router(x_flat)                 # (BT, E)
        topv, topi = torch.topk(logits, k=self.top_k, dim=-1)   # (BT, k), (BT, k)
        w = torch.softmax(topv, dim=-1)              # (BT, k)

        y_flat = torch.zeros_like(x_flat)

        # For each slot in top-k, dispatch to experts
        for j in range(self.top_k):
            idx_e = topi[:, j]          # (BT,)
            w_e = w[:, j]               # (BT,)
            for e in range(self.n_experts):
                m = (idx_e == e)
                if m.any():
                    x_sel = x_flat[m]
                    y_sel = self.experts[e](x_sel)
                    y_flat[m] += y_sel * w_e[m].unsqueeze(-1)

        y = y_flat.reshape(B, T, D)
        return y + self.council(y)

class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn: nn.Module,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn = ffn
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm attention
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(a)

        # Pre-norm FFN / MoE
        h = self.ln2(x)
        f = self.ffn(h)
        x = x + self.drop(f)
        return x
