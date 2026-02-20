# Training Harness (Side-by-side on 1 GPU)

## Goal
Train Structured S and Dense D_a on the same batch stream and evaluate side-by-side every N steps.

## Loop (per step)
1) sample batch (same for both models)
2) forward/backward/step S
3) forward/backward/step D_a
4) eval every eval_every steps on fixed IID/OOD/perturb sets
5) log JSONL: metrics + config + compute proxy + VRAM snapshot
6) checkpoint (optional for PoC; enable once signal appears)

## Outputs
All artifacts go under:
  /store/speedy/dualbrain/out/bihmoe-poc/<run_id>/

## Determinism
- fixed seeds
- fixed eval sets saved to disk
- log git commit hash + pip freeze (or pacman -Q torch/cuda)
