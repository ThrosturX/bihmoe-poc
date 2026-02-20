# North Star: Minimal PoC

## Question
Does bilateral hierarchical routing + reconciliation produce a measurable OOD/generalization/reliability signal
vs a dense compute-matched baseline, on controlled tasks?

## Models
S: Structured bilateral hierarchical MoE (two hemispheres; intra-hemisphere experts; expert reconciliation; hemisphere reconciliation).
D_a: Dense baseline matched to S on expected active compute (proxy FLOPs/token).

Optional later:
D_p: Dense baseline matched to S on total parameters (upper-bound "plum pudding" comparison).

## Tasks
- Synthetic suite with IID + OOD splits.
- Include a structure-break perturbation (e.g., bind-shuffle).
- Add at least one additional OOD axis: length extrapolation OR role-swap OR compositional novelty.

## Evaluation cadence
- Eval every 500–1000 steps on fixed IID/OOD/perturb sets.
- Log metrics in JSONL.

## Early-kill criteria (PoC success if ANY)
1) S > D_a on OOD by clear margin at same step budget (and not just IID).
2) S degrades less under structure-break perturbation.
3) Hemisphere disagreement predicts errors (useful reliability signal), better than entropy.

PoC failure (early kill):
- No meaningful separation in OOD/robustness and no disagreement signal within small budget.

## Reporting requirement
Every eval batch can be rendered to English (question+answer) for grant review.
