# Model choice: stage-2 checkpoint (S2CK) vs fine-tuned checkpoint (FT)

- S2CK: `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/vortex_gino_full/best_model.pt` (conservation {})
- FT: `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/vortex_gino_finetune/best_model.pt` (conservation {'net_circulation': True})
- both evaluated with `scripts/evaluate_vortex.py --splits train val test` (R1 settings), same code, same GPU
- means over the six in-regime cases V1-V4, S1, S2 unless stated; noise level = seed spread (max - min over S2CK, seed1, seed2; same architecture and stages 1-2, different seeds)
- wall time: `scripts/paper_ft/step_timing.py`, one `model.step` at S2 frame 0 (N = 2880), NVIDIA RTX 2000 Ada Generation

| metric | S2CK | FT | FT - S2CK | seed spread | FT worse than S2CK by more than the spread? |
|---|---|---|---|---|---|
| TF grid u | 0.05352 | 0.05499 | 0.00147 | 0.001166 | **YES** |
| TF grid u (training-case mean) | 0.04352 | 0.04531 | 0.001787 | 0.0004545 | **YES** |
| TF grid omega | 0.06617 | 0.06883 | 0.002661 | 0.00327 | no |
| TF grid omega (training-case mean) | 0.05278 | 0.05584 | 0.003061 | 0.0007192 | **YES** |
| TF particle u | 0.02579 | 0.02582 | 2.652e-05 | 0.000601 | no |
| TF particle u (training-case mean) | 0.02286 | 0.02282 | -3.125e-05 | 0.001093 | no |
| TF particle grad u | 0.03505 | 0.03395 | -0.001105 | 0.001282 | no |
| TF particle grad u (training-case mean) | 0.0331 | 0.03238 | -0.0007212 | 0.001382 | no |
| TF rate s | 0.0603 | 0.05597 | -0.004329 | 0.00256 | no |
| TF rate s (training-case mean) | 0.06295 | 0.06021 | -0.002741 | 0.002547 | no |
| divergences (of 6) | 0 | 0 | 0 | 0 | no |
| D at step 30 | 0.03031 | 0.02867 | -0.001637 | 0.002918 | no |
| D at step 90 | 0.1404 | 0.1249 | -0.01545 | 0.03661 | no |
| D at step 180 | 0.7459 | 0.3193 | -0.4265 | 0.2129 | no |
| e_ring at t*=10 | 0.1121 | 0.134 | 0.02191 | 0.08266 | no |
| VPT_0.1 | 10.42 | 9.255 | -1.165 | 2.124 | no |
| VPT_0.25 | 15.48 | 14.05 | -1.42 | 3.404 | no |
| pass-throughs matched | 17 | 18 | 1 | 3 | no |
| pass-throughs true | 20 | 20 | 0 | 0 | (info) |
| first-event timing error, mean (t*) | 0.1297 | 0.1716 | 0.04191 | 0.05346 | no |
| first-event timing error, max (t*) | 0.5038 | 0.5688 | 0.065 | 0.3389 | no |
| core ratio at step 90 | 2.866 | 1.903 | -0.9628 | 0.431 | (info) |
| |log core ratio| at step 90 | 0.9889 | 0.5652 | -0.4236 | 0.09312 | no |
| core ratio at step 180 | 20.01 | 6.053 | -13.95 | 4.274 | (info) |
| |log core ratio| at step 180 | 2.783 | 1.686 | -1.097 | 0.09045 | no |
| net circulation drift at t*=10 | 0.02505 | 2.055e-07 | -0.02505 | 0.007977 | no |
| centred impulse drift at t*=10 | 0.0515 | 0.03584 | -0.01566 | 0.03069 | no |
| wall time per saved interval, N=2880 (ms) | 172.8 | 173 | 0.2513 | -- | n/a (no seed spread); worse by 0.251 |

## Per-case values behind the flagged metrics (and the rollout headline numbers)

| case | S2CK diverged | FT diverged | S2CK e_ring(10) | FT e_ring(10) | S2CK VPT_0.1 | FT VPT_0.1 | S2CK matched/true | FT matched/true |
|---|---|---|---|---|---|---|---|---|
| V1 | False | False | 0.0920 | 0.1056 | 10.14 | 9.91 | 4/5 | 5/5 |
| V2 | False | False | 0.1761 | 0.2549 | 6.12 | 4.75 | 1/1 | 1/1 |
| V3 | False | False | 0.1619 | 0.1812 | 9.36 | 9.15 | 4/5 | 4/5 |
| V4 | False | False | 0.1606 | 0.1790 | 9.40 | 9.17 | 5/5 | 4/5 |
| S1 | False | False | 0.0544 | 0.0642 | 13.39 | 6.72 | 1/2 | 2/2 |
| S2 | False | False | 0.0276 | 0.0190 | 14.11 | 15.84 | 2/2 | 2/2 |

## Switching gate (author's rule, 2026-12-14): particle errors and rollout metrics

FT is adopted unless it is worse than S2CK by more than the seed spread on one of these rows.

| metric | S2CK | FT | FT - S2CK | seed spread | worse beyond spread? |
|---|---|---|---|---|---|
| TF particle u | 0.02579 | 0.02582 | 2.652e-05 | 0.000601 | no |
| TF particle grad u | 0.03505 | 0.03395 | -0.001105 | 0.001282 | no |
| TF rate s | 0.0603 | 0.05597 | -0.004329 | 0.00256 | no |
| divergences (of 6) | 0 | 0 | 0 | 0 | no |
| VPT_0.1 | 10.42 | 9.255 | -1.165 | 2.124 | no |
| VPT_0.25 | 15.48 | 14.05 | -1.42 | 3.404 | no |
| e_ring at t*=10 | 0.1121 | 0.134 | 0.02191 | 0.08266 | no |
| pass-throughs matched | 17 | 18 | 1 | 3 | no |
| first-event timing error, mean (t*) | 0.1297 | 0.1716 | 0.04191 | 0.05346 | no |
| first-event timing error, max (t*) | 0.5038 | 0.5688 | 0.065 | 0.3389 | no |
| D at step 30 | 0.03031 | 0.02867 | -0.001637 | 0.002918 | no |
| D at step 90 | 0.1404 | 0.1249 | -0.01545 | 0.03661 | no |

Gate: passed (no row worse beyond the seed spread).

## Per-case teacher-forced grid errors (all 19 cases; seed range = min-max over S2CK, seed1, seed2)

| case | E(u) S2CK | E(u) FT | FT - S2CK | seed range | E(w) S2CK | E(w) FT | FT - S2CK | seed range |
|---|---|---|---|---|---|---|---|---|
| T1 | 0.0434 | 0.0462 | +0.0028 | 0.0430-0.0436 | 0.0543 | 0.0571 | +0.0028 | 0.0527-0.0547 |
| T2 | 0.0420 | 0.0436 | +0.0016 | 0.0412-0.0420 | 0.0488 | 0.0479 | -0.0009 | 0.0473-0.0488 |
| T3 | 0.0507 | 0.0512 | +0.0005 | 0.0507-0.0515 | 0.0542 | 0.0575 | +0.0032 | 0.0537-0.0553 |
| T4 | 0.0413 | 0.0442 | +0.0029 | 0.0407-0.0413 | 0.0369 | 0.0380 | +0.0011 | 0.0366-0.0378 |
| T5 | 0.0449 | 0.0473 | +0.0025 | 0.0442-0.0449 | 0.0610 | 0.0619 | +0.0009 | 0.0591-0.0634 |
| T6 | 0.0433 | 0.0441 | +0.0008 | 0.0429-0.0440 | 0.0414 | 0.0442 | +0.0028 | 0.0404-0.0417 |
| T7 | 0.0437 | 0.0457 | +0.0020 | 0.0437-0.0439 | 0.0479 | 0.0456 | -0.0023 | 0.0470-0.0479 |
| T8 | 0.0388 | 0.0401 | +0.0014 | 0.0388-0.0402 | 0.0778 | 0.0946 | +0.0168 | 0.0778-0.0873 |
| V1 | 0.0414 | 0.0443 | +0.0029 | 0.0407-0.0414 | 0.0377 | 0.0394 | +0.0017 | 0.0368-0.0383 |
| V2 | 0.0924 | 0.0936 | +0.0012 | 0.0875-0.0952 | 0.0726 | 0.0714 | -0.0012 | 0.0655-0.0726 |
| V3 | 0.0467 | 0.0488 | +0.0021 | 0.0467-0.0482 | 0.0583 | 0.0620 | +0.0037 | 0.0542-0.0596 |
| V4 | 0.0472 | 0.0479 | +0.0007 | 0.0472-0.0491 | 0.1395 | 0.1448 | +0.0054 | 0.1319-0.1395 |
| S1 | 0.0494 | 0.0503 | +0.0009 | 0.0492-0.0505 | 0.0583 | 0.0618 | +0.0035 | 0.0556-0.0583 |
| S2 | 0.0441 | 0.0452 | +0.0011 | 0.0441-0.0443 | 0.0306 | 0.0335 | +0.0029 | 0.0305-0.0319 |
| O1 | 0.1064 | 0.1076 | +0.0012 | 0.1025-0.1142 | 0.2012 | 0.2002 | -0.0010 | 0.1767-0.2012 |
| O2 | 0.8695 | 0.8596 | -0.0100 | 0.8677-0.8695 | 1.5448 | 1.6025 | +0.0577 | 1.5172-1.5979 |
| O3 | 0.2887 | 0.2740 | -0.0146 | 0.2702-0.3238 | 0.5686 | 0.6346 | +0.0660 | 0.5138-0.5755 |
| O4 | 0.1090 | 0.1117 | +0.0027 | 0.1019-0.1090 | 0.1105 | 0.1110 | +0.0004 | 0.1105-0.1134 |
| G1 | 0.0450 | 0.0448 | -0.0002 | 0.0447-0.0460 | 0.0415 | 0.0436 | +0.0021 | 0.0412-0.0418 |

## Decision

**Do not switch silently: FT is worse than S2CK by more than the seed spread on:**
- TF grid u: S2CK 0.05352, FT 0.05499 (worse by 0.00147; seed spread 0.00117)
- TF grid u (training-case mean): S2CK 0.04352, FT 0.04531 (worse by 0.00179; seed spread 0.000454)
- TF grid omega (training-case mean): S2CK 0.05278, FT 0.05584 (worse by 0.00306; seed spread 0.000719)

## Decision taken (2026-12-14, by the author)

FT is the paper model. The brief's all-metrics rule failed on three teacher-forced grid metrics (table above); the
author's switching gate (particle errors and rollout metrics, section "Switching gate") passed, so the runs proceed
with FT. The teacher-forced grid trade-off (E(u), E(omega), S2CK vs FT, with seed spread) is recorded in numbers.md
(section "Stage 3 trade-off"). All paper runs: scripts/paper_ft/run_paper_ft.sh -> .experiments/paper_ft.
