# Architecture: Bilateral Hierarchical MoE with Reconciliation (BiH-MoE)

## Goal (PoC)
Test whether structured conditional compute + reconciliation yields OOD/robustness/reliability signal vs a dense compute-matched baseline.

## High-level blocks
1) **Embedding + Shared Stem**
   - Token embedding + optional positional encoding.
   - 0–N shared dense transformer blocks.

2) **Two Hemispheres (L/R)**
   - Each hemisphere receives the same stem activations.
   - Each hemisphere contains its own expert pool(s) and router(s).

3) **Intra-hemisphere MoE FFN (per selected blocks)**
   - Standard attention sublayer (dense).
   - FFN replaced by MoE:
     - Experts: E experts per hemisphere for that layer.
     - Routing: top-k (initially fixed k ∈ {1,2}).
     - Optional load-balancing loss.

4) **Expert Reconciliation (within hemisphere)**
   - Selected expert outputs are combined by a small "council" aggregator.
   - Minimal PoC choices:
     - (A) gated sum (learned gating over selected experts),
     - (B) 1 attention block over a small set of expert outputs.

5) **Inter-hemisphere Reconciliation**
   - Low-bandwidth "workspace" tokens W (e.g., 4–8 tokens) act as the callosal bus.
   - Hemispheres write to workspace; workspace attends back to hemispheres.
   - Schedule: every N blocks (start N=2).

6) **Head**
   - Prediction head reads from workspace (and/or merged hemisphere summaries).

## Minimal PoC hyperparameter defaults (proposed)
- d_model: 256–384
- layers: 4–8 total
- seq_len: 64–256
- hemispheres: 2
- MoE layers: 1–2 (middle blocks)
- experts per hemisphere per MoE layer: 4–8
- top-k: 1 or 2
- workspace tokens: 4–8
- reconciliation frequency: every 2 blocks

## Required ablation toggles (for diagnosis)
- disable hemispheres (merge early)
- disable intra-hemisphere MoE (dense FFN)
- disable expert reconciliation (simple sum)
- disable inter-hemisphere reconciliation (no workspace cross-talk)
- fixed-k vs adaptive-k (optional later)

## Logging signals (structured model)
- expert usage histogram (per layer, per hemisphere)
- expert usage entropy (per eval split)
- hemisphere disagreement proxy (e.g., KL between hemisphere logits or summary cosine distance)
