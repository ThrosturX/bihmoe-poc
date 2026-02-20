from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from .blocks import DenseFFN, MoEFFN, TransformerBlock

class StructuredBiHMoE(nn.Module):
    """
    Returns:
      logits: (B,V)
    If return_aux=True:
      (logits, aux) where aux contains hemisphere logits and disagreement proxies.
    """
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers_stem: int,
        n_layers_hemi: int,
        d_ff_dense: int,
        d_ff_expert: int,
        n_experts: int,
        top_k: int,
        workspace_tokens: int = 4,
        reconcile_every: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.workspace_tokens = workspace_tokens
        self.reconcile_every = max(1, reconcile_every)

        self.tok = nn.Embedding(vocab_size, d_model)

        self.stem = nn.ModuleList([
            TransformerBlock(d_model, n_heads, DenseFFN(d_model, d_ff_dense, dropout=dropout), dropout=dropout)
            for _ in range(n_layers_stem)
        ])

        def hemi_blocks():
            blocks = []
            for i in range(n_layers_hemi):
                if (i % 2) == 1:
                    ffn = MoEFFN(d_model, d_ff_expert, n_experts=n_experts, top_k=top_k, dropout=dropout, council_mlp=True)
                else:
                    ffn = DenseFFN(d_model, d_ff_dense, dropout=dropout)
                blocks.append(TransformerBlock(d_model, n_heads, ffn, dropout=dropout))
            return nn.ModuleList(blocks)

        self.left = hemi_blocks()
        self.right = hemi_blocks()

        self.workspace = nn.Parameter(torch.zeros(workspace_tokens, d_model))

        self.w_to_lr = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.l_to_w = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.r_to_w = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor, return_aux: bool = False):
        B, T = input_ids.shape
        x = self.tok(input_ids)

        for b in self.stem:
            x = b(x)

        w = self.workspace.unsqueeze(0).expand(B, self.workspace_tokens, self.d_model)
        xl = x
        xr = x

        n = min(len(self.left), len(self.right))
        for i in range(n):
            xl = self.left[i](xl)
            xr = self.right[i](xr)

            if ((i + 1) % self.reconcile_every) == 0:
                lr = torch.cat([xl, xr], dim=1)

                dw, _ = self.w_to_lr(w, lr, lr, need_weights=False)
                w = w + dw

                dl, _ = self.l_to_w(xl, w, w, need_weights=False)
                dr, _ = self.r_to_w(xr, w, w, need_weights=False)
                xl = xl + dl
                xr = xr + dr

        # Workspace head
        y = w.mean(dim=1)
        y = self.ln(y)
        logits = self.head(y)

        if not return_aux:
            return logits

        # Hemisphere summaries + logits for disagreement signal
        yl = self.ln(xl.mean(dim=1))
        yr = self.ln(xr.mean(dim=1))
        logits_l = self.head(yl)
        logits_r = self.head(yr)

        # Symmetric KL (per batch element)
        pl = torch.softmax(logits_l.float(), dim=-1)
        pr = torch.softmax(logits_r.float(), dim=-1)
        kl_lr = torch.sum(pl * (pl.clamp_min(1e-9).log() - pr.clamp_min(1e-9).log()), dim=-1)
        kl_rl = torch.sum(pr * (pr.clamp_min(1e-9).log() - pl.clamp_min(1e-9).log()), dim=-1)
        sym_kl = 0.5 * (kl_lr + kl_rl)

        aux = {
            "logits_l": logits_l,
            "logits_r": logits_r,
            "sym_kl": sym_kl,
        }
        return logits, aux
