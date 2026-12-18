# Numbers for the [X] placeholders and the quoted values

Source evaluation: `.experiments/paper_ft/eval/all` (checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/vortex_gino_finetune/best_model.pt`, epoch 13).

## E39 Results (teacher-forced)

- training: grid u 0.045, grid w 0.056, particle u 0.023, particle grad u 0.032, rate 0.060
- validation: grid u 0.059, grid w 0.079, particle u 0.027, particle grad u 0.038, rate 0.054
- test (in regime): grid u 0.048, grid w 0.048, particle u 0.023, particle grad u 0.026, rate 0.059
- test (out of regime): grid u 0.338, grid w 0.637, particle u 0.197, particle grad u 0.215, rate 0.504
- test ($64^3$ grid): grid u 0.045, grid w 0.044, particle u 0.021, particle grad u 0.029, rate 0.051
- velocity error share, val + in-regime test: 5% strongest-vorticity nodes 0.040, far field 0.037
- S1: projection ratio (u_amp) 0.998, min correlation 0.9980
- S2: projection ratio (u_amp) 0.991, min correlation 0.9987

## E39 Results (rollouts; validation + in-regime test = V1-V4, S1, S2)

- e_x at t*=5: 0.08--0.14; at the end: 0.45--0.66; persistence at the end: 6.08--10.53
- e_ring at t*=10: 0.019--0.255; VPT_0.1: 4.7--15.8; VPT_0.25: 9.2--22.2
- sum|Gamma| drift at t*=10: 0.017--0.044; at the end: 0.016--0.222
- impulse drift at t*=10 (centred): 0.014--0.057; origin-based: 0.014--0.057; truth changes by 0.0001--0.0005
- pass-through events predicted: 18 of 20; first event relative time error mean 2.3%, max 6.5%
- diverged: 0/6

## E42 Super-resolution

- V3 vs V4 predicted ring states: max |dz| 0.006 R0 and max |dR| 0.001 R0 up to t*=10; over the whole rollout 0.031 / 0.063 R0
- V3 vs V4 relative difference, exact_field: median 0.65%, max 2.00%
- V3 vs V4 relative difference, decoded_field: median 0.81%, max 2.27%
- V3 vs V4 relative difference, latent: median 0.26%, max 0.60%
- V3 vs V4 relative difference, encoder_grid: median 0.44%, max 1.01%
- T6 (32^3) vs G1 (64^3) grid u: 0.044 vs 0.045; grid w 0.044 vs 0.044

## E44a Error amplification

- exact operator, 2 RK4 substeps: e_x at the end 0.080--0.091 (mean 0.085); e_ring(10) 0.004--0.009; max e_ring over the trajectory 0.057
- exact operator, 4 RK4 substeps: e_x at the end 0.087--0.191 (mean 0.125); e_ring(10) 0.006--0.013; max e_ring over the trajectory 0.185
- exact operator, 8 RK4 substeps: e_x at the end 0.087--0.193 (mean 0.124); e_ring(10) 0.006--0.013; max e_ring over the trajectory 0.188
- ~+ impulse projection (origin-based impulse; diverged 0/6): VPT_0.1 9.3 -> 8.5; impulse drift at t*=10 0.014--0.057 -> 0.000--0.000; e_x(10) 0.18 -> 0.22
- windows (model, n=132): median e_x after 60 intervals 0.123, median e_ring 0.067
- windows (exact, n=132): median e_x after 60 intervals 0.058, median e_ring 0.003

## E41 Time complexity / E38 hyper-parameters

- GPU (MT-GINO, direct summation): NVIDIA GeForce RTX 5070 Ti; parameters: 19,462,953
- CPU (FLOWVPM FMM): AMD Ryzen 9 9900X 12-Core Processor, 24 Julia threads; p=6, ncrit=60, theta=0.3, shrink_recenter, autotune p/ncrit on, rho/sigma=1

### Per saved frame (headline): evolve the particles over dt = 0.0129483 AND reconstruct (u, grad u) on a 64^3 grid
- MT-GINO: model.step (2 RK4 substeps, relaxation, residual) + grid decode; direct and FMM: FLOWVPM scheme, 4 RK3 steps with relaxation = 16 evaluations at the particles + 1 at the grid

| N | MT-GINO, overlap | MT-GINO, fixed | direct (GPU) | FMM, overlap | FMM, fixed |
|---|---|---|---|---|---|
| 1440 | 614.6 ms | 608.4 ms | 73.9 ms | 5.97 s | 5.97 s |
| 2880 | 411.3 ms | 416.1 ms | 149.4 ms | 7.18 s | 7.23 s |
| 5760 | 274.9 ms | 300.1 ms | 350.1 ms | 5.88 s | 6.54 s |
| 11520 | 261.4 ms | 398.8 ms | 870.0 ms | 6.52 s | 7.15 s |
| 23040 | 350.0 ms | 1.12 s | 2.45 s | 7.19 s | 9.07 s |
| 46080 | 669.8 ms | 4.08 s | 7.81 s | 10.09 s | 13.23 s |
| 92160 | 1.45 s | 15.92 s | 27.38 s | 17.94 s | 26.13 s |
| 184320 | 3.22 s | 63.06 s | 101.33 s | 44.25 s | 71.85 s |
| 368640 | 6.79 s | -- | -- | 122.26 s | -- |

| frame, grid (N=5760) | MT-GINO | direct (GPU) | FMM |
|---|---|---|---|
| 32^3 | 153.0 ms | 124.2 ms | 1.09 s |
| 64^3 | 302.9 ms | 349.9 ms | 6.29 s |
| 96^3 | 703.1 ms | 962.5 ms | 34.40 s |
| 128^3 | 1.27 s | 2.16 s | 76.29 s |

### Breakdown: one (u, grad u) evaluation at the particles, and field reconstruction alone

| N | MT-GINO, overlap | MT-GINO, fixed | direct (GPU) | FMM, overlap | FMM, fixed |
|---|---|---|---|---|---|
| 1440 | 7.0 ms | 6.9 ms | 0.3 ms | 27.6 ms | 27.1 ms |
| 2880 | 10.7 ms | 7.9 ms | 1.3 ms | 98.8 ms | 107.5 ms |
| 5760 | 13.7 ms | 13.4 ms | 5.8 ms | 26.3 ms | 71.4 ms |
| 11520 | 20.7 ms | 35.1 ms | 22.5 ms | 52.3 ms | 67.0 ms |
| 23040 | 37.4 ms | 126.2 ms | 89.7 ms | 100.3 ms | 158.3 ms |
| 46080 | 79.0 ms | 484.3 ms | 360.1 ms | 258.8 ms | 416.6 ms |
| 92160 | 175.9 ms | 1.93 s | 1.45 s | 691.6 ms | 1.10 s |
| 184320 | 387.2 ms | 7.75 s | 5.82 s | 2.16 s | 3.64 s |
| 368640 | 830.6 ms | 31.47 s | 24.64 s | 6.66 s | 12.65 s |

| field grid (N=5760) | MT-GINO | direct (GPU) | FMM |
|---|---|---|---|
| 32^3 | 11.3 ms | 32.3 ms | 590.4 ms |
| 64^3 | 26.7 ms | 258.1 ms | 5.76 s |
| 96^3 | 70.8 ms | 870.7 ms | 33.91 s |
| 128^3 | 153.1 ms | 2.06 s | 75.51 s |

- FMM accuracy vs FLOWVPM direct summation (relative L2, u / grad u): fixed_sigma N=1440: 1.0e-15 / 9.6e-16; fixed_sigma N=2880: 1.5e-15 / 1.4e-15; fixed_sigma N=5760: 2.1e-15 / 2.0e-15; fixed_sigma N=11520: 2.0e-05 / 3.5e-05; overlap_preserving N=1440: 1.0e-15 / 9.6e-16; overlap_preserving N=2880: 1.0e-04 / 1.3e-04; overlap_preserving N=5760: 6.1e-06 / 9.7e-06; overlap_preserving N=11520: 1.3e-05 / 2.7e-05

## Core rotation per saved interval (R8; justifies 2 RK4 substeps)

- definition: theta = |Omega_p| dt_saved, Omega_p = meridional angular velocity about the ring's |Gamma|-weighted core centre line; train split without the isolated ring, every 5th frame, rho < 0.2
- |Gamma|-weighted core mean theta: median 1.28 rad, p10-p90 0.59-1.88
- all core particles: p10/p50/p90/p99 = 0.56/1.27/1.90/2.50

| rho | n | theta p10 | p50 | p90 |
|---|---|---|---|---|
| [0.000, 0.025) | 21905 | 0.45 | 1.62 | 2.56 |
| [0.025, 0.050) | 99551 | 1.00 | 1.75 | 2.26 |
| [0.050, 0.075) | 297608 | 0.70 | 1.35 | 1.77 |
| [0.075, 0.100) | 123852 | 0.51 | 1.05 | 1.37 |
| [0.100, 0.150) | 24388 | 0.25 | 0.48 | 0.93 |
| [0.150, 0.200) | 2584 | 0.18 | 0.24 | 0.40 |

| case | dt | theta p50 | p90 | swept p50 |
|---|---|---|---|---|
| isolated_N320_g20p000_sigma0p080 | 0.0065 | 1.79 | 3.26 | 1.75 |
| leapfrog_N160_d0p750_g0p500 | 0.0129 | 0.89 | 1.75 | 1.09 |
| leapfrog_N160_d1p000_g0p750 | 0.0129 | 1.22 | 1.70 | 1.22 |
| leapfrog_N160_d2p000_g1p000 | 0.0129 | 1.43 | 2.29 | 1.44 |
| leapfrog_N320_d0p750_g0p750 | 0.0129 | 1.20 | 1.76 | 1.22 |
| leapfrog_N320_d1p000_g0p500 | 0.0129 | 0.85 | 1.99 | 1.06 |
| leapfrog_N320_d1p000_g1p000 | 0.0129 | 1.51 | 1.94 | 1.51 |
| leapfrog_N320_d1p250_g0p750 | 0.0129 | 1.16 | 1.98 | 1.17 |

| theta | Euler | RK4, 1 step | RK4, 2 substeps |
|---|---|---|---|
| 1.00 | 1.414 | 0.994 | 0.9998 |
| 1.28 | 1.627 | 0.975 | 0.9991 |
| 1.50 | 1.803 | 0.941 | 0.9977 |
| 1.88 | 2.133 | 0.809 | 0.9914 |
| 2.00 | 2.236 | 0.745 | 0.9878 |
| 2.50 | 2.693 | 0.508 | 0.9574 |
| 3.00 | 3.162 | 1.505 | 0.8863 |

## Stage 3 trade-off: teacher-forced grid error, S2CK (stages 1-2) vs FT (the paper model)

Same code, settings and GPU for all four evaluations (scripts/paper_ft/run_paper_ft.sh, stage M0); seed spread = max - min over S2CK and the two extra seeds of stages 1-2.

- E(u), in-regime cases V1-V4, S1, S2: S2CK 0.0535, FT 0.0550 (FT - S2CK = +0.0015, +2.7%); seed spread 0.0012 (seeds 0.0533-0.0545)
- E(omega), in-regime cases V1-V4, S1, S2: S2CK 0.0662, FT 0.0688 (FT - S2CK = +0.0027, +4.0%); seed spread 0.0033 (seeds 0.0629-0.0662)
- E(u), training cases T1-T8: S2CK 0.0435, FT 0.0453 (FT - S2CK = +0.0018, +4.1%); seed spread 0.0005 (seeds 0.0433-0.0438)
- E(omega), training cases T1-T8: S2CK 0.0528, FT 0.0558 (FT - S2CK = +0.0031, +5.8%); seed spread 0.0007 (seeds 0.0528-0.0535)

## Figure-derived numbers (figures.py)

- fig_windows: fit e(n) = a (exp(lambda n) - 1) to the MT-GINO median e_ring: lambda = 0.0050 per saved interval (a = 0.19), fit range n = 1-60 (60 points), rms log10 residual 0.009
- fig_cost: crossover with direct summation at N = {'fixed_sigma': 5260.899274941869, 'overlap_preserving': 5040.156765314888}; GPU NVIDIA GeForce RTX 5070 Ti; CPU AMD Ryzen 9 9900X 12-Core Processor, 24 threads; frame = {'dt': 0.012948257848620415, 'model_substeps': 2, 'direct_solver_steps': 4, 'direct_evaluations_per_frame': 17, 'frame_grid': 64}
- fig_rings: exact operator max deviation from the reference 0.078 R0 -> shown
- fig_fields: {"case": "S2", "frame": 42, "tstar": 5.438268363116712, "first_true_passthrough": 5.378618663826844, "plane_points": [200, 300]}
- fig_parity: {"cases": ["S1", "S2"], "E": {"u": 0.02383393794298172, "J": 0.025835633277893066, "s": 0.06067078560590744}}
- fig_out_of_regime: {"in_regime_mean_E_u": 0.05499294606086455}
- figA_training: {"stage1_epochs": 30, "stage2_epochs": 50, "stage3_epochs": 14, "stage3_hours": 2.6167166993353104, "stages12_hours": 1.5602067637443542}

## Wall times (run_paper_ft.sh)

- wall time .experiments/paper_ft/model_choice/s2ck: 714 s
- wall time .experiments/paper_ft/model_choice/ft: 726 s
- wall time .experiments/paper_ft/model_choice/seed1: 684 s
- wall time .experiments/paper_ft/model_choice/seed2: 683 s
- evaluation .experiments/paper_ft/eval/all: 812 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/eval/exact_sub2: 1736 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/eval/exact_sub4: 2968 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/eval/exact_sub8: 5496 s on NVIDIA RTX 2000 Ada Generation
- stage-3 training ablation_no_near_field_ft: 1527 s on NVIDIA GeForce RTX 5070 Ti (ok)
- evaluation .experiments/paper_ft/eval/retrain_no_near_field_ft: 65 s on NVIDIA GeForce RTX 5070 Ti
- evaluation .experiments/paper_ft/eval/no_residual: 445 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/eval/no_relaxation: 199 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/eval/substeps1: 253 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/eval/substeps4: 888 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/eval/impulse: 421 s on NVIDIA RTX 2000 Ada Generation
- stage-3 training ablation_mean_encoder_ft: 2252 s on NVIDIA GeForce RTX 5070 Ti (ok)
- evaluation .experiments/paper_ft/eval/stage1: 430 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/eval/retrain_mean_encoder_ft: 102 s on NVIDIA GeForce RTX 5070 Ti
- evaluation .experiments/paper_ft/eval/stages12: 433 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/eval/stages12_proj: 438 s on NVIDIA RTX 2000 Ada Generation
- stage-3 training ablation_absolute_frame_eq_ft: 2223 s on NVIDIA GeForce RTX 5070 Ti (ok)
- evaluation .experiments/paper_ft/eval/retrain_absolute_frame_eq_ft: 107 s on NVIDIA GeForce RTX 5070 Ti
- stage-3 training ablation_stretching_ft: 2198 s on NVIDIA GeForce RTX 5070 Ti (ok)
- evaluation .experiments/paper_ft/eval/retrain_stretching_ft: 75 s on NVIDIA GeForce RTX 5070 Ti
- training wall time: 2.6 h over 14 epochs (epoch time incl. validation)
