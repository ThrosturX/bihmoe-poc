from __future__ import annotations
import torch
import torch.nn as nn
from .blocks import DenseFFN, MoEFFN, TransformerBlock

class StructuredBiHMoE(nn.Module):
    """
    V2: biologically nudged
      (a) Forced asymmetry:
          - Left hemisphere uses local attention window.
          - Right hemisphere uses global attention and can receive embedding noise.
      (b) Competitive callosum:
          - Workspace write uses winner-take-most gating between L and R write proposals.
      (c) Optic chiasm:
          - Optional hemisphere-specific type bias at embedding time (keys/mids/values/noise/special).
          - In practice, set stem_layers=0 in configs to avoid shared-stem crutch.

    Also supports:
      - MoE router warmup (round-robin expert) via global_step < moe_warmup_steps.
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
        pad_id: int = 0,
        fuse: str = "mean",
        moe_warmup_steps: int = 0,

        # (a) asymmetry knobs
        left_local_window: int = 0,     # 0 = full attention; otherwise +/- window
        right_noise_std: float = 0.0,   # std of embedding noise injected into right hemi during training

        # (b) competitive callosum knobs
        callosum_competitive: bool = True,
        callosum_tau: float = 1.0,      # softmax temperature (smaller -> more winner-take-most)

        # (c) optic chiasm knobs (task-range-aware type bias)
        chiasm_enabled: bool = False,
        noise_vocab: int = 16,
        key_start: int = -1, key_count: int = 0,
        mid_start: int = -1, mid_count: int = 0,
        val_start: int = -1, val_count: int = 0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.workspace_tokens = workspace_tokens
        self.reconcile_every = max(1, reconcile_every)
        self.pad_id = int(pad_id)
        self.fuse = fuse
        self.moe_warmup_steps = int(moe_warmup_steps)

        self.left_local_window = int(left_local_window)
        self.right_noise_std = float(right_noise_std)

        self.callosum_competitive = bool(callosum_competitive)
        self.callosum_tau = float(callosum_tau)

        self.chiasm_enabled = bool(chiasm_enabled)
        self.noise_vocab = int(noise_vocab)
        self.key_start, self.key_count = int(key_start), int(key_count)
        self.mid_start, self.mid_count = int(mid_start), int(mid_count)
        self.val_start, self.val_count = int(val_start), int(val_count)

        self.tok = nn.Embedding(vocab_size, d_model)

        # Type embeddings per hemisphere (optic chiasm bias)
        # types: 0=PAD,1=SPECIAL(BOS/SEP),2=NOISE,3=KEY,4=MID,5=VAL,6=OTHER
        self.n_types = 7
        if self.chiasm_enabled:
            self.type_L = nn.Embedding(self.n_types, d_model)
            self.type_R = nn.Embedding(self.n_types, d_model)

        # Shared stem (keep configurable; set to 0 for “no crutch”)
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

        # Workspace (callosum bus)
        self.workspace = nn.Parameter(torch.zeros(workspace_tokens, d_model))

        # Competitive workspace write: separate write attentions + gate
        self.w_to_l = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.w_to_r = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.write_gate = nn.Linear(d_model, 1)

        # Hemispheres read workspace (low bandwidth)
        self.l_to_w = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.r_to_w = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def _type_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: (B,T) -> type_ids: (B,T)
        B, T = input_ids.shape
        tid = torch.full_like(input_ids, 6)  # OTHER

        # PAD
        tid = torch.where(input_ids == self.pad_id, torch.zeros_like(tid), tid)

        # SPECIAL
        tid = torch.where((input_ids == 1) | (input_ids == 2), torch.full_like(tid, 1), tid)

        # NOISE range
        n0 = 3
        n1 = n0 + max(0, self.noise_vocab)
        tid = torch.where((input_ids >= n0) & (input_ids < n1), torch.full_like(tid, 2), tid)

        # KEY range
        if self.key_count > 0 and self.key_start >= 0:
            ks, ke = self.key_start, self.key_start + self.key_count
            tid = torch.where((input_ids >= ks) & (input_ids < ke), torch.full_like(tid, 3), tid)

        # MID range
        if self.mid_count > 0 and self.mid_start >= 0:
            ms, me = self.mid_start, self.mid_start + self.mid_count
            tid = torch.where((input_ids >= ms) & (input_ids < me), torch.full_like(tid, 4), tid)

        # VAL range
        if self.val_count > 0 and self.val_start >= 0:
            vs, ve = self.val_start, self.val_start + self.val_count
            tid = torch.where((input_ids >= vs) & (input_ids < ve), torch.full_like(tid, 5), tid)

        return tid

    def _last_nonpad(self, input_ids: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        nonpad = (input_ids != self.pad_id).to(torch.long)
        lengths = nonpad.sum(dim=1).clamp_min(1) - 1
        idx = lengths.view(-1, 1, 1).expand(-1, 1, h.size(-1))
        return h.gather(dim=1, index=idx).squeeze(1)

    def _band_mask(self, T: int, window: int, device) -> torch.Tensor:
        # bool mask: True = disallow attention
        i = torch.arange(T, device=device).view(T, 1)
        j = torch.arange(T, device=device).view(1, T)
        mask = (j < (i - window)) | (j > (i + window))
        return mask  # (T,T)

    def forward(self, input_ids: torch.Tensor, return_aux: bool = False, global_step: int | None = None):
        B, T = input_ids.shape
        key_padding_mask = (input_ids == self.pad_id)  # (B,T) bool, True => ignore

        x = self.tok(input_ids)
        lb_total = None

        # Shared stem (if enabled)
        for b in self.stem:
            x = b(x, key_padding_mask=key_padding_mask)

        # Optic chiasm: hemisphere-specific type bias at embedding stage
        if self.chiasm_enabled:
            tid = self._type_ids(input_ids)
            xl = x + self.type_L(tid)
            xr = x + self.type_R(tid)
        else:
            xl = x
            xr = x

        # Right hemisphere noisy embedding (training only)
        if self.training and self.right_noise_std > 0.0:
            xr = xr + (self.right_noise_std * torch.randn_like(xr))

        # Workspace init
        w = self.workspace.unsqueeze(0).expand(B, self.workspace_tokens, self.d_model)

        # Warmup routing: round-robin expert index
        warmup_active = (global_step is not None and global_step < self.moe_warmup_steps)
        warmup_expert = int(global_step) if warmup_active else None

        # Left local attention mask (shared across layers)
        left_attn_mask = None
        if self.left_local_window and self.left_local_window > 0:
            left_attn_mask = self._band_mask(T, self.left_local_window, device=input_ids.device)

        n = min(len(self.left), len(self.right))

        gate_L_mean = None
        gate_R_mean = None

        for i in range(n):
            # Left: local attention
            if isinstance(self.left[i].ffn, MoEFFN) and warmup_active:
                xl = self.left[i](xl, attn_mask=left_attn_mask, key_padding_mask=key_padding_mask, ffn_kwargs={"warmup_expert": warmup_expert})
            else:
                xl = self.left[i](xl, attn_mask=left_attn_mask, key_padding_mask=key_padding_mask)

            # Right: global attention
            if isinstance(self.right[i].ffn, MoEFFN) and warmup_active:
                xr = self.right[i](xr, key_padding_mask=key_padding_mask, ffn_kwargs={"warmup_expert": warmup_expert})
            else:
                xr = self.right[i](xr, key_padding_mask=key_padding_mask)

            # Accumulate MoE load-balance loss (only meaningful when router is active)
            for block in (self.left[i], self.right[i]):
                ffn = getattr(block, "ffn", None)
                lb = getattr(ffn, "last_lb_loss", None)
                if lb is not None:
                    lb_total = lb if lb_total is None else (lb_total + lb)

            # Reconcile periodically
            if ((i + 1) % self.reconcile_every) == 0:
                # Competitive workspace write: separate proposals
                dwL, _ = self.w_to_l(w, xl, xl, need_weights=False, key_padding_mask=key_padding_mask)
                dwR, _ = self.w_to_r(w, xr, xr, need_weights=False, key_padding_mask=key_padding_mask)

                if self.callosum_competitive:
                    sL = self.write_gate(dwL.float())  # (B,W,1)
                    sR = self.write_gate(dwR.float())  # (B,W,1)
                    scores = torch.cat([sL, sR], dim=-1)  # (B,W,2)
                    g = torch.softmax(scores / max(1e-6, self.callosum_tau), dim=-1)  # (B,W,2)
                    gL = g[..., 0:1].to(dwL.dtype)
                    gR = g[..., 1:2].to(dwR.dtype)
                    dw = (gL * dwL) + (gR * dwR)
                    gate_L_mean = float(g[..., 0].mean().item())
                    gate_R_mean = float(g[..., 1].mean().item())
                else:
                    dw = dwL + dwR

                w = w + dw

                # Hemispheres read workspace
                dl, _ = self.l_to_w(xl, w, w, need_weights=False)
                dr, _ = self.r_to_w(xr, w, w, need_weights=False)
                xl = xl + dl
                xr = xr + dr

        # Heads: merge + query-aware last-token
        y_merge = self.ln(w.mean(dim=1))
        logits_merge = self.head(y_merge)

        y_l_last = self.ln(self._last_nonpad(input_ids, xl))
        y_r_last = self.ln(self._last_nonpad(input_ids, xr))
        logits_l_last = self.head(y_l_last)
        logits_r_last = self.head(y_r_last)

        logits = (logits_merge + logits_l_last + logits_r_last) / 3.0 if self.fuse == "mean" else logits_merge

        if not return_aux:
            return logits

        # disagreement on query-aware hemisphere distributions
        pl = torch.softmax(logits_l_last.float(), dim=-1)
        pr = torch.softmax(logits_r_last.float(), dim=-1)
        kl_lr = torch.sum(pl * (pl.clamp_min(1e-9).log() - pr.clamp_min(1e-9).log()), dim=-1)
        kl_rl = torch.sum(pr * (pr.clamp_min(1e-9).log() - pl.clamp_min(1e-9).log()), dim=-1)
        sym_kl = 0.5 * (kl_lr + kl_rl)

        aux = {
            "sym_kl": sym_kl,
            "warmup_active": bool(warmup_active),
            "gate_L_mean": gate_L_mean,
            "gate_R_mean": gate_R_mean,
            "lb_loss": (lb_total if lb_total is not None else torch.zeros((), device=input_ids.device)),
        }
        return logits, aux
