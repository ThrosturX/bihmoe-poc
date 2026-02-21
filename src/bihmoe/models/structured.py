from __future__ import annotations
import torch
import torch.nn as nn
from .blocks import DenseFFN, MoEFFN, TransformerBlock

class StructuredBiHMoE(nn.Module):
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
        pad_id: int = 0,
        fuse: str = "mean",
        moe_warmup_steps: int = 0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.workspace_tokens = workspace_tokens
        self.reconcile_every = max(1, reconcile_every)
        self.pad_id = int(pad_id)
        self.fuse = fuse
        self.moe_warmup_steps = int(moe_warmup_steps)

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

    def _last_nonpad(self, input_ids: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        nonpad = (input_ids != self.pad_id).to(torch.long)
        lengths = nonpad.sum(dim=1).clamp_min(1) - 1
        idx = lengths.view(-1, 1, 1).expand(-1, 1, h.size(-1))
        return h.gather(dim=1, index=idx).squeeze(1)

    def forward(self, input_ids: torch.Tensor, return_aux: bool = False, global_step: int | None = None):
        B, T = input_ids.shape
        x = self.tok(input_ids)

        lb_total = None

        for b in self.stem:
            x = b(x)

        w = self.workspace.unsqueeze(0).expand(B, self.workspace_tokens, self.d_model)
        xl = x
        xr = x

        warmup_active = (global_step is not None and global_step < self.moe_warmup_steps)
        # round-robin expert index so all experts get trained during warmup
        warmup_expert = None
        if warmup_active:
            # if there are multiple MoE layers, using the same expert per step is fine for PoC;
            # we can later vary per-layer if needed.
            warmup_expert = int(global_step)  # MoEFFN will mod by n_experts

        n = min(len(self.left), len(self.right))
        for i in range(n):
            ffn_kwargs = None
            if warmup_active:
                # Only MoE layers accept warmup_expert; DenseFFN will ignore because we don't pass kwargs there.
                if isinstance(self.left[i].ffn, MoEFFN):
                    ffn_kwargs = {"warmup_expert": warmup_expert}
                xl = self.left[i](xl, ffn_kwargs=ffn_kwargs)
                ffn_kwargs = {"warmup_expert": warmup_expert} if isinstance(self.right[i].ffn, MoEFFN) else None
                xr = self.right[i](xr, ffn_kwargs=ffn_kwargs)
            else:
                xl = self.left[i](xl)
                xr = self.right[i](xr)

            # accumulate lb loss if present (only meaningful when router is active)
            for block in (self.left[i], self.right[i]):
                ffn = getattr(block, "ffn", None)
                lb = getattr(ffn, "last_lb_loss", None)
                if lb is not None:
                    lb_total = lb if lb_total is None else (lb_total + lb)

            if ((i + 1) % self.reconcile_every) == 0:
                lr = torch.cat([xl, xr], dim=1)
                dw, _ = self.w_to_lr(w, lr, lr, need_weights=False)
                w = w + dw
                dl, _ = self.l_to_w(xl, w, w, need_weights=False)
                dr, _ = self.r_to_w(xr, w, w, need_weights=False)
                xl = xl + dl
                xr = xr + dr

        y_merge = self.ln(w.mean(dim=1))
        logits_merge = self.head(y_merge)

        y_l_last = self.ln(self._last_nonpad(input_ids, xl))
        y_r_last = self.ln(self._last_nonpad(input_ids, xr))
        logits_l_last = self.head(y_l_last)
        logits_r_last = self.head(y_r_last)

        logits = (logits_merge + logits_l_last + logits_r_last) / 3.0 if self.fuse == "mean" else logits_merge

        if not return_aux:
            return logits

        pl = torch.softmax(logits_l_last.float(), dim=-1)
        pr = torch.softmax(logits_r_last.float(), dim=-1)
        kl_lr = torch.sum(pl * (pl.clamp_min(1e-9).log() - pr.clamp_min(1e-9).log()), dim=-1)
        kl_rl = torch.sum(pr * (pr.clamp_min(1e-9).log() - pl.clamp_min(1e-9).log()), dim=-1)
        sym_kl = 0.5 * (kl_lr + kl_rl)

        aux = {
            "sym_kl": sym_kl,
            "lb_loss": (lb_total if lb_total is not None else torch.zeros((), device=input_ids.device)),
            "warmup_active": bool(warmup_active),
        }
        return logits, aux
