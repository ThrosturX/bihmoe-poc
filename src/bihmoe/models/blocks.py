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

    Warmup mode:
      - If warmup_expert is not None: ignore the learned router and route ALL tokens to that expert.
      - Use round-robin warmup_expert = global_step % n_experts to train all experts deterministically.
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

        self.council = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        ) if council_mlp else nn.Identity()

        # Stats (optional)
        self.last_counts = None
        self.last_prob_mean = None
        self.last_lb_loss = None

    def forward(self, x: torch.Tensor, warmup_expert: int | None = None) -> torch.Tensor:
        """
        x: (B, T, D)
        warmup_expert: if set, routes all tokens to that expert (no learned routing).
        """
        B, T, D = x.shape
        BT = B * T
        x_flat = x.reshape(BT, D)

        # Warmup: deterministic expert selection, no router usage.
        if warmup_expert is not None:
            e = int(warmup_expert) % self.n_experts
            y_flat = self.experts[e](x_flat)
            y = y_flat.reshape(B, T, D)
            # Stats: all mass on one expert; lb loss disabled in warmup
            counts = torch.zeros((self.n_experts,), device=x.device, dtype=torch.float32)
            counts[e] = 1.0
            self.last_counts = counts
            self.last_prob_mean = None
            self.last_lb_loss = torch.zeros((), device=x.device)
            return y + self.council(y)

        # Normal learned routing
        logits = self.router(x_flat)                  # (BT, E)
        probs = torch.softmax(logits.float(), dim=-1) # (BT, E) in fp32 for stability

        topv, topi = torch.topk(logits, k=self.top_k, dim=-1)        # (BT, k)
        w = torch.softmax(topv.float(), dim=-1).to(x.dtype)          # (BT, k)

        # Switch-style-ish load balance stats (top-1 assignment)
        assign = topi[:, 0]
        ones = torch.ones((BT,), device=x.device, dtype=torch.float32)
        counts = torch.zeros((self.n_experts,), device=x.device, dtype=torch.float32)
        counts.scatter_add_(0, assign, ones)
        counts = counts / float(BT)
        prob_mean = probs.mean(dim=0)
        lb_loss = (self.n_experts * torch.sum(counts * prob_mean))

        self.last_counts = counts
        self.last_prob_mean = prob_mean
        self.last_lb_loss = lb_loss

        y_flat = torch.zeros_like(x_flat)

        for j in range(self.top_k):
            idx_e = topi[:, j]
            w_e = w[:, j]
            for e in range(self.n_experts):
                m = (idx_e == e)
                if m.any():
                    x_sel = x_flat[m]
                    y_sel = self.experts[e](x_sel)
                    y_flat[m] += y_sel * w_e[m].unsqueeze(-1)

        y = y_flat.reshape(B, T, D)
        return y + self.council(y)

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn: nn.Module, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn = ffn
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, ffn_kwargs: dict | None = None) -> torch.Tensor:
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(a)

        h = self.ln2(x)
        if ffn_kwargs:
            f = self.ffn(h, **ffn_kwargs)
        else:
            f = self.ffn(h)
        x = x + self.drop(f)
        return x
