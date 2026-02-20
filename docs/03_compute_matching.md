# Compute Matching: Minimal and Consistent Proxy

## Why
The PoC needs interpretable outcomes. "Structured lost" is meaningless if the baseline got more active compute per token.

## Definitions
- **Total params**: includes all experts (even if not active per token).
- **Active params per token (expected)**:
  - Dense: ~all FFN + attn params participate per token.
  - MoE: only top-k expert FFNs participate (plus routers/reconciliation overhead).

## PoC baseline choice
Primary comparator is:
- D_a: dense compute-matched baseline approximating the structured model's *expected active compute per token*.

Optional later:
- D_p: dense total-parameter-matched baseline (upper-bound "plum pudding" test).

## Proxy method (PoC)
We will match based on:
- expected active FFN compute:
  - structured: k * FFN_expert(d_model, d_ff_expert) + reconciliation_overhead
  - dense: FFN_dense(d_model, d_ff_dense)
- attention kept identical between models for fairness.

We will document chosen d_ff_dense relative to:
- E experts, top-k, d_ff_expert, and reconciliation module size.

## Logging
For each run, log:
- d_model, layers, seq_len
- E, k, d_ff_expert, d_ff_dense
- estimated proxy FLOPs/token
- wall clock throughput (tokens/s)

## Quick PoC formula (current implementation)
We currently match attention depth by setting:

- `dense_layers = stem_layers + 2 * hemi_layers`

For FFN compute, the StructuredBiHMoE implementation uses MoE on odd-indexed hemisphere layers:
- `moe_per_hemi = floor(hemi_layers / 2)`
- `dense_per_hemi = hemi_layers - moe_per_hemi`  (i.e., ceil)

Equivalent FFN "d_ff units" across the structured forward (stem + both hemispheres):

- `ffn_units = stem_layers*dff_dense + 2*dense_per_hemi*dff_dense + 2*moe_per_hemi*topk*dff_expert`

Then choose:

- `dense_dff = ffn_units / dense_layers`  (rounded to a convenient multiple, e.g. 256)

Use `scripts/compute_match.py` to compute this quickly.
