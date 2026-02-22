# Preliminary Results (bihmoe PoC)

These results compare **Structured (S)** vs **Dense baseline (D)** on the **twohop_bind** task.
We report **accuracy** and deltas **Δ = S − D** at fixed training steps. The key stress tests are:

- **ood_long**: longer + noisier sequences (long-range/noise generalization)
- **braid**: presentation shift designed to break adjacency shortcuts

## Key finding
At **step=4000** with the Schedule-2+Ramp+BraidMix curriculum, **ood_long Δ is positive across seeds (3/3)**.

---

## Table 1 — Replication across seeds (twohop_bind, step=4000)

| Seed | IID Δ | OOD Δ | OOD_LONG Δ | BRAID Δ | PERT Δ |
|---:|---:|---:|---:|---:|---:|
| 11 | +0.004 | -0.016 | **+0.043** | **+0.047** | +0.016 |
| 22 | +0.023 | +0.012 | **+0.051** | -0.004 | -0.008 |
| 33 | +0.035 | +0.012 | **+0.027** | **+0.031** | **+0.047** |

Raw KEYLINEs:
- Seed 11: `KEYLINE step=4000 iid 0.293/0.289 (Δ +0.004) ood 0.117/0.133 (Δ -0.016) ood_long 0.055/0.012 (Δ +0.043) braid 0.277/0.230 (Δ +0.047) pert 0.289/0.273 (Δ +0.016)`
- Seed 22: `KEYLINE step=4000 iid 0.277/0.254 (Δ +0.023) ood 0.090/0.078 (Δ +0.012) ood_long 0.051/0.000 (Δ +0.051) braid 0.270/0.273 (Δ -0.004) pert 0.281/0.289 (Δ -0.008)`
- Seed 33: `KEYLINE step=4000 iid 0.324/0.289 (Δ +0.035) ood 0.082/0.070 (Δ +0.012) ood_long 0.035/0.008 (Δ +0.027) braid 0.289/0.258 (Δ +0.031) pert 0.289/0.242 (Δ +0.047)`

---

## Table 2 — Ablations (seed 11, step=4000)

| Condition | IID Δ | OOD Δ | OOD_LONG Δ | BRAID Δ | PERT Δ |
|---|---:|---:|---:|---:|---:|
| No-asymmetry (run 1) | +0.008 | -0.027 | **+0.062** | **+0.059** | +0.012 |
| No-asymmetry (run 2) | +0.012 | -0.023 | **+0.047** | **+0.055** | +0.008 |
| No callosum competition | +0.020 | -0.035 | **+0.047** | **+0.047** | +0.008 |

Raw KEYLINEs:
- No-asym (1): `KEYLINE step=4000 iid 0.297/0.289 (Δ +0.008) ood 0.105/0.133 (Δ -0.027) ood_long 0.074/0.012 (Δ +0.062) braid 0.289/0.230 (Δ +0.059) pert 0.285/0.273 (Δ +0.012)`
- No-asym (2): `KEYLINE step=4000 iid 0.301/0.289 (Δ +0.012) ood 0.109/0.133 (Δ -0.023) ood_long 0.059/0.012 (Δ +0.047) braid 0.285/0.230 (Δ +0.055) pert 0.281/0.273 (Δ +0.008)`
- No-comp: `KEYLINE step=4000 iid 0.309/0.289 (Δ +0.020) ood 0.098/0.133 (Δ -0.035) ood_long 0.059/0.012 (Δ +0.047) braid 0.277/0.230 (Δ +0.047) pert 0.281/0.273 (Δ +0.008)`

---

## Notes / caveats
- These are pilot-scale results on a synthetic compositional task.
- Late-phase interference can occur (braid sometimes regresses at very long training), hence the choice of step=4000 for replication.

## Next steps
- Expand to 5–10 seeds at step=4000 for tighter statistics.
- Add a stricter eval-only holdout split (ood_long2) beyond the phase-2 training distribution.
