# Roadmap

## Current best-known setting
- Task: `twohop_bind`
- Config: `configs/poc_twohop_sched2_ramp_braid.yaml`
- Panel: seeds 11/22/33, steps=4000

## Immediate next experiments (high value)
1) Add stricter holdout split `ood_long2` (harder than any trained-long distribution).
2) 5–10 seed panel at step=4000 (tighten stats).
3) Disable reconciliation entirely (is workspace exchange essential?).
4) Scale the toy task to "word problems":
   - produce natural language question/answer renderings for each sample
   - evaluate whether the same curriculum/structure helps.

## Engineering follow-ups
- Optional: checkpoint/resume for long runs.
- Optional: CI smoke test that runs 1–2 steps and imports all modules.
