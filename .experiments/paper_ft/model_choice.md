# Model choice: stage-2 checkpoint (S2CK) vs fine-tuned checkpoint (FT)

- S2CK: `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/vortex_gino_full/best_model.pt` (conservation {})
- FT: `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/vortex_gino_finetune/best_model.pt` (conservation {'net_circulation': True})
- both evaluated with `scripts/evaluate_vortex.py --splits train val test` (R1 settings), same code, same GPU
- means over the six in-regime cases V1-V4, S1, S2 unless stated; noise level = seed spread (max - min over S2CK, seed1, seed2; same architecture and stages 1-2, different seeds)
- wall time: `scripts/paper_ft/step_timing.py`, one `model.step` at S2 frame 0 (N = 2880), NVIDIA RTX 2000 Ada Generation

| metric | S2CK | FT | FT - S2CK | seed spread | FT worse than S2CK by more than the spread? |
|---|---|---|---|---|---|
| TF grid u | 0.05352 | 0.05499 | 0.001471 | 0.001166 | **YES** |
| TF grid u (training-case mean) | 0.04352 | 0.04531 | 0.001787 | 0.0004544 | **YES** |
| TF grid omega | 0.07444 | 0.07142 | -0.003025 | 0.00252 | no |
| TF grid omega (training-case mean) | 0.05834 | 0.05603 | -0.002314 | 0.001121 | no |
| TF particle u | 0.02579 | 0.02582 | 2.657e-05 | 0.0006009 | no |
| TF particle u (training-case mean) | 0.02286 | 0.02282 | -3.123e-05 | 0.001092 | no |
| TF particle grad u | 0.03505 | 0.03395 | -0.001105 | 0.001282 | no |
| TF particle grad u (training-case mean) | 0.0331 | 0.03238 | -0.0007212 | 0.001382 | no |
| TF rate s | 0.0603 | 0.05597 | -0.004329 | 0.00256 | no |
| TF rate s (training-case mean) | 0.06295 | 0.06021 | -0.002741 | 0.002547 | no |
| divergences (of 6) | 0 | 0 | 0 | 0 | no |
| D at step 30 | 0.03031 | 0.02867 | -0.001637 | 0.002919 | no |
| D at step 90 | 0.1407 | 0.1249 | -0.01578 | 0.03544 | no |
| D at step 180 | 0.7476 | 0.3288 | -0.4188 | 0.1775 | no |
| e_ring at t*=10 | 0.112 | 0.134 | 0.02194 | 0.08251 | no |
| VPT_0.1 | 10.42 | 9.255 | -1.163 | 1.904 | no |
| VPT_0.25 | 15.49 | 14.06 | -1.434 | 3.434 | no |
| pass-throughs matched | 18 | 18 | 0 | 3 | no |
| pass-throughs true | 20 | 20 | 0 | 0 | (info) |
| first-event timing error, mean (t*) | 0.1297 | 0.1716 | 0.04189 | 0.05347 | no |
| first-event timing error, max (t*) | 0.5038 | 0.5688 | 0.06499 | 0.339 | no |
| core ratio at step 90 | 2.869 | 1.903 | -0.9664 | 0.4123 | (info) |
| |log core ratio| at step 90 | 0.99 | 0.5653 | -0.4247 | 0.09073 | no |
| core ratio at step 180 | 20.48 | 6.072 | -14.4 | 4.281 | (info) |
| |log core ratio| at step 180 | 2.807 | 1.701 | -1.106 | 0.1009 | no |
| net circulation drift at t*=10 | 0.02508 | 2.024e-07 | -0.02508 | 0.006313 | no |
| centred impulse drift at t*=10 | 0.05161 | 0.03584 | -0.01577 | 0.03117 | no |
| wall time per saved interval, N=2880 (ms) | 172.7 | 172.9 | 0.2087 | -- | n/a (no seed spread); worse by 0.209 |

## Per-case values behind the flagged metrics (and the rollout headline numbers)

| case | S2CK diverged | FT diverged | S2CK e_ring(10) | FT e_ring(10) | S2CK VPT_0.1 | FT VPT_0.1 | S2CK matched/true | FT matched/true |
|---|---|---|---|---|---|---|---|---|
| V1 | False | False | 0.0920 | 0.1056 | 10.14 | 9.91 | 4/5 | 5/5 |
| V2 | False | False | 0.1760 | 0.2549 | 6.12 | 4.75 | 1/1 | 1/1 |
| V3 | False | False | 0.1615 | 0.1812 | 9.37 | 9.15 | 5/5 | 4/5 |
| V4 | False | False | 0.1608 | 0.1790 | 9.40 | 9.17 | 5/5 | 4/5 |
| S1 | False | False | 0.0544 | 0.0642 | 13.37 | 6.72 | 1/2 | 2/2 |
| S2 | False | False | 0.0275 | 0.0190 | 14.11 | 15.84 | 2/2 | 2/2 |

## Switching gate (author's rule, 2026-12-14): particle errors and rollout metrics

FT is adopted unless it is worse than S2CK by more than the seed spread on one of these rows.

| metric | S2CK | FT | FT - S2CK | seed spread | worse beyond spread? |
|---|---|---|---|---|---|
| TF particle u | 0.02579 | 0.02582 | 2.657e-05 | 0.0006009 | no |
| TF particle grad u | 0.03505 | 0.03395 | -0.001105 | 0.001282 | no |
| TF rate s | 0.0603 | 0.05597 | -0.004329 | 0.00256 | no |
| divergences (of 6) | 0 | 0 | 0 | 0 | no |
| VPT_0.1 | 10.42 | 9.255 | -1.163 | 1.904 | no |
| VPT_0.25 | 15.49 | 14.06 | -1.434 | 3.434 | no |
| e_ring at t*=10 | 0.112 | 0.134 | 0.02194 | 0.08251 | no |
| pass-throughs matched | 18 | 18 | 0 | 3 | no |
| first-event timing error, mean (t*) | 0.1297 | 0.1716 | 0.04189 | 0.05347 | no |
| first-event timing error, max (t*) | 0.5038 | 0.5688 | 0.06499 | 0.339 | no |
| D at step 30 | 0.03031 | 0.02867 | -0.001637 | 0.002919 | no |
| D at step 90 | 0.1407 | 0.1249 | -0.01578 | 0.03544 | no |

Gate: passed (no row worse beyond the seed spread).

## Per-case teacher-forced grid errors (all 19 cases; seed range = min-max over S2CK, seed1, seed2)

| case | E(u) S2CK | E(u) FT | FT - S2CK | seed range | E(w) S2CK | E(w) FT | FT - S2CK | seed range |
|---|---|---|---|---|---|---|---|---|
| T1 | 0.0434 | 0.0462 | +0.0028 | 0.0430-0.0436 | 0.0581 | 0.0577 | -0.0004 | 0.0567-0.0586 |
| T2 | 0.0420 | 0.0436 | +0.0016 | 0.0412-0.0420 | 0.0508 | 0.0448 | -0.0060 | 0.0498-0.0508 |
| T3 | 0.0507 | 0.0512 | +0.0005 | 0.0507-0.0515 | 0.0608 | 0.0527 | -0.0081 | 0.0608-0.0630 |
| T4 | 0.0413 | 0.0442 | +0.0029 | 0.0407-0.0413 | 0.0377 | 0.0382 | +0.0004 | 0.0374-0.0386 |
| T5 | 0.0449 | 0.0473 | +0.0025 | 0.0442-0.0449 | 0.0671 | 0.0643 | -0.0029 | 0.0656-0.0692 |
| T6 | 0.0433 | 0.0441 | +0.0008 | 0.0429-0.0440 | 0.0495 | 0.0460 | -0.0035 | 0.0492-0.0497 |
| T7 | 0.0437 | 0.0457 | +0.0020 | 0.0437-0.0439 | 0.0521 | 0.0465 | -0.0056 | 0.0513-0.0522 |
| T8 | 0.0388 | 0.0401 | +0.0014 | 0.0388-0.0402 | 0.0906 | 0.0980 | +0.0074 | 0.0906-0.1003 |
| V1 | 0.0414 | 0.0443 | +0.0029 | 0.0407-0.0414 | 0.0381 | 0.0386 | +0.0005 | 0.0372-0.0388 |
| V2 | 0.0924 | 0.0936 | +0.0012 | 0.0875-0.0952 | 0.0794 | 0.0700 | -0.0094 | 0.0736-0.0794 |
| V3 | 0.0467 | 0.0488 | +0.0021 | 0.0467-0.0482 | 0.0631 | 0.0629 | -0.0002 | 0.0598-0.0643 |
| V4 | 0.0472 | 0.0479 | +0.0007 | 0.0472-0.0491 | 0.1772 | 0.1728 | -0.0045 | 0.1709-0.1772 |
| S1 | 0.0494 | 0.0503 | +0.0009 | 0.0492-0.0505 | 0.0565 | 0.0503 | -0.0063 | 0.0550-0.0569 |
| S2 | 0.0441 | 0.0452 | +0.0011 | 0.0441-0.0443 | 0.0323 | 0.0339 | +0.0016 | 0.0322-0.0335 |
| O1 | 0.1064 | 0.1076 | +0.0012 | 0.1025-0.1142 | 0.2041 | 0.2019 | -0.0022 | 0.1799-0.2041 |
| O2 | 0.8695 | 0.8596 | -0.0100 | 0.8677-0.8695 | 1.6677 | 1.7119 | +0.0442 | 1.6518-1.7384 |
| O3 | 0.2887 | 0.2740 | -0.0146 | 0.2702-0.3238 | 0.5687 | 0.6346 | +0.0659 | 0.5138-0.5756 |
| O4 | 0.1090 | 0.1117 | +0.0027 | 0.1019-0.1090 | 0.1123 | 0.1116 | -0.0006 | 0.1123-0.1150 |
| G1 | 0.0450 | 0.0448 | -0.0002 | 0.0447-0.0460 | 0.0295 | 0.0289 | -0.0006 | 0.0291-0.0303 |

## Decision

**Do not switch silently: FT is worse than S2CK by more than the seed spread on:**
- TF grid u: S2CK 0.05352, FT 0.05499 (worse by 0.00147; seed spread 0.00117)
- TF grid u (training-case mean): S2CK 0.04352, FT 0.04531 (worse by 0.00179; seed spread 0.000454)

## Decision taken (2026-12-14, by the author; re-checked 2026-12-17 against the exact grid vorticity)

FT is the paper model. The brief's all-metrics rule fails on the teacher-forced grid velocity only (E(u): in-regime
0.0535 -> 0.0550, training 0.0435 -> 0.0453; table above). With the exact grid vorticity targets (2026-12-17, see
analysis/REPORT.md item 1) FT is better than S2CK on E(omega) (0.0744 -> 0.0714 in regime); with the old FLOWVPM
targets the training-case E(omega) had also been flagged (0.0528 -> 0.0558). The author's switching gate (particle errors and rollout metrics, section
"Switching gate") passes, so the runs proceed with FT. The trade-off (E(u), E(omega), S2CK vs FT, with seed spread) is
recorded in numbers.md (section "Stage 3 trade-off"). All paper runs: scripts/paper_ft/run_paper_ft.sh ->
.experiments/paper_ft.
