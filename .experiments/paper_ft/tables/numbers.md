# Numbers for the [X] placeholders and the quoted values

Source evaluation: `.experiments/paper_ft/eval/all` (checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/vortex_gino_finetune/best_model.pt`, epoch 13).

## E39 Results (teacher-forced)

- training: grid u 0.045, grid w 0.056, particle u 0.023, particle grad u 0.032, rate 0.060
- validation: grid u 0.059, grid w 0.086, particle u 0.027, particle grad u 0.038, rate 0.054
- test (in regime): grid u 0.048, grid w 0.042, particle u 0.023, particle grad u 0.026, rate 0.059
- test (out of regime): grid u 0.164, grid w 0.316, particle u 0.138, particle grad u 0.215, rate 0.288
- test ($64^3$ grid): grid u 0.045, grid w 0.029, particle u 0.021, particle grad u 0.029, rate 0.051
- velocity error share, val + in-regime test: 5% strongest-vorticity nodes 0.043, far field 0.034
- S1: projection ratio (u_amp) 0.998, min correlation 0.9980
- S2: projection ratio (u_amp) 0.991, min correlation 0.9987

## E39 Results (rollouts; validation + in-regime test = V1-V4, S1, S2)

- e_x at t*=5: 0.08--0.14; at the end: 0.14--0.39; persistence at the end: 4.20--7.05
- e_ring at t*=10: 0.019--0.255; VPT_0.1: 4.7--15.5; VPT_0.25: 9.2--15.5
- sum|Gamma| drift at t*=10: 0.017--0.044; at the end: 0.008--0.090
- impulse drift at t*=10 (centred): 0.014--0.057; origin-based: 0.014--0.057; truth changes by 0.0001--0.0005
- pass-through events predicted: 14 of 14; first event relative time error mean 2.3%, max 6.5%
- diverged: 0/6

## E42 Super-resolution

- V3 vs V4 predicted ring states: max |dz| 0.006 R0 and max |dR| 0.001 R0 up to t*=10; over the whole rollout 0.019 / 0.011 R0
- V3 vs V4 relative difference, exact_field: median 0.65%, max 2.00%
- V3 vs V4 relative difference, decoded_field: median 0.81%, max 2.27%
- V3 vs V4 relative difference, latent: median 0.26%, max 0.60%
- V3 vs V4 relative difference, encoder_grid: median 0.44%, max 1.01%
- T6 (32^3) vs G1 (64^3) grid u: 0.044 vs 0.045; grid w 0.046 vs 0.029

## E44a Error amplification

- exact operator, 2 RK4 substeps: e_x at the end 0.054--0.093 (mean 0.080); e_ring(10) 0.004--0.009; max e_ring over the trajectory 0.022
- exact operator, 4 RK4 substeps: e_x at the end 0.054--0.112 (mean 0.089); e_ring(10) 0.006--0.013; max e_ring over the trajectory 0.061
- exact operator, 8 RK4 substeps: e_x at the end 0.056--0.114 (mean 0.091); e_ring(10) 0.006--0.013; max e_ring over the trajectory 0.062
- ~+ impulse projection (origin-based impulse; diverged 0/6): VPT_0.1 9.2 -> 8.5; impulse drift at t*=10 0.014--0.057 -> 0.000--0.000; e_x(10) 0.18 -> 0.22
- windows (model, n=120): median e_x after 60 intervals 0.118, median e_ring 0.063
- windows (exact, n=120): median e_x after 60 intervals 0.054, median e_ring 0.003

## E41 Time complexity / E38 hyper-parameters

- GPU (MT-GINO, direct summation): NVIDIA GeForce RTX 5070 Ti; parameters: 19,462,953
- CPU (FLOWVPM FMM): AMD Ryzen 9 9900X 12-Core Processor, 24 Julia threads; p=6, ncrit=60, theta=0.3, shrink_recenter, autotune p/ncrit on, rho/sigma=1

### Per saved frame (headline): evolve the particles over dt = 0.0129483 AND reconstruct (u, grad u) on a 64^3 grid
- MT-GINO: model.step (2 RK4 substeps, relaxation, residual) + grid decode; direct and FMM: FLOWVPM scheme, 4 RK3 steps with relaxation = 16 evaluations at the particles + 1 at the grid

| N | MT-GINO, overlap | MT-GINO, fixed | direct (GPU) | FMM, overlap | FMM, fixed |
|---|---|---|---|---|---|
| 1440 | 94.3 ms | 90.8 ms | 73.9 ms | 5.97 s | 5.97 s |
| 2880 | 105.2 ms | 101.8 ms | 149.4 ms | 7.18 s | 7.23 s |
| 5760 | 129.6 ms | 148.0 ms | 350.1 ms | 5.88 s | 6.54 s |
| 11520 | 185.8 ms | 327.6 ms | 870.0 ms | 6.52 s | 7.15 s |
| 23040 | 321.8 ms | 1.09 s | 2.45 s | 7.19 s | 9.07 s |
| 46080 | 657.8 ms | 4.00 s | 7.81 s | 10.09 s | 13.23 s |
| 92160 | 1.44 s | 15.76 s | 27.39 s | 17.94 s | 26.13 s |
| 184320 | 3.16 s | -- | 101.34 s | 44.25 s | 71.85 s |
| 368640 | 6.78 s | -- | -- | 122.26 s | -- |

| frame, grid (N=5760) | MT-GINO | direct (GPU) | FMM |
|---|---|---|---|
| 32^3 | 132.9 ms | 124.3 ms | 1.09 s |
| 64^3 | 148.2 ms | 350.1 ms | 6.29 s |
| 96^3 | 190.8 ms | 962.9 ms | 34.40 s |
| 128^3 | 271.4 ms | 2.16 s | 76.29 s |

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
- E(omega), in-regime cases V1-V4, S1, S2: S2CK 0.0744, FT 0.0714 (FT - S2CK = -0.0030, -4.1%); seed spread 0.0025 (seeds 0.0719-0.0744)
- E(u), training cases T1-T8: S2CK 0.0435, FT 0.0453 (FT - S2CK = +0.0018, +4.1%); seed spread 0.0005 (seeds 0.0433-0.0438)
- E(omega), training cases T1-T8: S2CK 0.0583, FT 0.0560 (FT - S2CK = -0.0023, -4.0%); seed spread 0.0011 (seeds 0.0583-0.0595)

## Figure-derived numbers (figures.py)

- fig_windows: fit e(n) = a (exp(lambda n) - 1) to the MT-GINO median e_ring: lambda = 0.0043 per saved interval (a = 0.209), fit range n = 1-60 (60 points), rms log10 residual 0.006
- fig_cost: crossover with direct summation at N = {'fixed_sigma': 1833.9364549289908, 'overlap_preserving': 1913.3643639768488}; GPU NVIDIA GeForce RTX 5070 Ti; CPU AMD Ryzen 9 9900X 12-Core Processor, 24 threads; frame = {'dt': 0.012948257848620415, 'model_substeps': 2, 'direct_solver_steps': 4, 'direct_evaluations_per_frame': 17, 'frame_grid': 64}
- fig_rings: exact operator max deviation from the reference 0.079 R0 -> shown
- fig_fields: {"case": "S2", "frame": 82, "tstar": 10.617571566085067, "true_passthroughs_tstar": [5.378618663826844, 15.933763545242696], "z1_minus_z2_over_R0": 1.2439573091227036, "plane": {"y": 0.0, "points_z_x": [300, 415], "half_extent_x_R0": 1.8, "half_extent_z_R0": 1.3, "centre": "particle centroid (x, z)"}, "omega_range_Gamma1_over_R0sq": 21.117061614990234, "streamline_seeds": 62, "plane_points": [300, 415]}
- fig_parity: {"cases": ["S1", "S2"], "E": {"u": 0.023833943530917168, "J": 0.02583560347557068, "s": 0.06067050248384476}}
- fig_out_of_regime: {"in_regime_mean_E_u": 0.054993054551775}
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
- stage-3 training ablation_seed1_ft: 2197 s on NVIDIA GeForce RTX 5070 Ti (ok)
- evaluation .experiments/paper_ft/eval/retrain_seed1_ft: 111 s on NVIDIA GeForce RTX 5070 Ti
- stage-3 training ablation_seed2_ft: 2261 s on NVIDIA GeForce RTX 5070 Ti (ok)
- evaluation .experiments/paper_ft/eval/retrain_seed2_ft: 115 s on NVIDIA GeForce RTX 5070 Ti
- evaluation .experiments/paper_ft/model_choice/s2ck: 1158 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/model_choice/ft: 773 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/model_choice/seed1: 686 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/model_choice/seed2: 692 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/eval/all: 812 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/eval/stage1: 429 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/eval/stages12: 430 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/eval/stages12_proj: 440 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/eval/retrain_no_near_field_ft: 263 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/eval/retrain_mean_encoder_ft: 405 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/eval/retrain_absolute_frame_eq_ft: 416 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/eval/retrain_stretching_ft: 281 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/eval/retrain_seed1_ft: 431 s on NVIDIA RTX 2000 Ada Generation
- evaluation .experiments/paper_ft/eval/retrain_seed2_ft: 448 s on NVIDIA RTX 2000 Ada Generation
- stage-1-2 training ablation_grid_only: 6098 s on NVIDIA RTX 2000 Ada Generation (ok)
- stage-1-2 training ablation_particle_only: 21705 s on NVIDIA RTX 2000 Ada Generation (ok)
- evaluation .experiments/paper_ft/eval/retrain_grid_only: 7 s on NVIDIA GeForce RTX 5070 Ti
- evaluation .experiments/paper_ft/eval/exact_sub2: 224 s on NVIDIA GeForce RTX 5070 Ti
- evaluation .experiments/paper_ft/eval/exact_sub4: 371 s on NVIDIA GeForce RTX 5070 Ti
- evaluation .experiments/paper_ft/eval/exact_sub8: 663 s on NVIDIA GeForce RTX 5070 Ti
- evaluation .experiments/paper_ft/eval/no_residual: 115 s on NVIDIA GeForce RTX 5070 Ti
- evaluation .experiments/paper_ft/eval/no_relaxation: 54 s on NVIDIA GeForce RTX 5070 Ti
- evaluation .experiments/paper_ft/eval/substeps1: 69 s on NVIDIA GeForce RTX 5070 Ti
- evaluation .experiments/paper_ft/eval/substeps4: 222 s on NVIDIA GeForce RTX 5070 Ti
- evaluation .experiments/paper_ft/eval/impulse: 110 s on NVIDIA GeForce RTX 5070 Ti
- stage-3 training ablation_particle_only_ft: 8435 s on NVIDIA RTX 2000 Ada Generation (ok)
- evaluation .experiments/paper_ft/eval/retrain_particle_only_ft: 430 s on NVIDIA RTX 2000 Ada Generation
- training wall time: 2.6 h over 14 epochs (epoch time incl. validation)

## Analysis (revision items 1-8)

Each line: value(s), then [script -> file].  Paper model: FT (.experiments/checkpoints/vortex_gino_finetune/best_model.pt).

### Item 1: target integrity (frames 10, 90, 170 of every case; O2 excluded)

- stored grid vorticity (as generated, FLOWVPM probe particles) vs exact: min 0.54%, median 1.59%, max 19.0% (S1); above 1% on T1, T2, T3, T5, T6, T7, T8, V1, V2, V3, S1, O4, G1 -> STOP; fixed: archives now hold the exact vorticity (scripts/paper_ft/fix_grid_vorticity.py; original kept as grid_vorticity_flowvpm) [scripts/paper_ft/check_targets.py -> .experiments/paper_ft/analysis/targets.json]
- FLOWVPM grid velocity vs exact (32^3 cases): min 0.29%, median 2.63%, max 5.40% [scripts/paper_ft/check_targets.py -> .experiments/paper_ft/analysis/targets.json]
- FLOWVPM grid velocity vs exact (G1 (64^3)): min 22.99%, median 22.99%, max 22.99% [scripts/paper_ft/check_targets.py -> .experiments/paper_ft/analysis/targets.json]
- stored particle gradient (FLOWVPM FMM + self term) vs direct exact: min 0.0006%, median 0.110%, max 0.408% [scripts/paper_ft/check_targets.py -> .experiments/paper_ft/analysis/targets.json]
- saved interval (t* units, 10 dt_mean): T1 0.1295, T2 0.1295, T3 0.1295, T4 0.1295, T5 0.1295, T6 0.1295, T7 0.1295, T8 0.0647, V1 0.1295, V2 0.1295, V3 0.1295, V4 0.1295, S1 0.1295, S2 0.1295, O1 0.1295, O3 0.0971, O4 0.0324, G1 0.1295 [scripts/paper_ft/check_targets.py -> .experiments/paper_ft/analysis/targets.json]
- FT E(omega), training T1-T8, every 10th frame: vs stored (FLOWVPM) W 0.0558, vs exact W 0.0560; target error 0.0249 [scripts/paper_ft/vorticity_target_effect.py -> .experiments/paper_ft/analysis/vorticity_target_effect.json]
- FT E(omega), in-regime V1-V4, S1, S2, every 10th frame: vs stored (FLOWVPM) W 0.0688, vs exact W 0.0714; target error 0.0293 [scripts/paper_ft/vorticity_target_effect.py -> .experiments/paper_ft/analysis/vorticity_target_effect.json]

### Item 2: stretching conditioning (V1-V4, S1, S2, every 10th frame from 10)

- kappa_s: median 27.7, p10 13.1, p90 101.3 (mean 56.5, n = 285120) [scripts/paper_ft/stretching_conditioning.py -> .experiments/paper_ft/analysis/stretching_conditioning.json]
- teacher-forced, in-regime mean: E((grad u_theta)^T Gamma/|Gamma|) 0.242, E(grad u_theta) 0.0339, E(s_theta) 0.0560 [scripts/paper_ft/stretching_conditioning.py -> .experiments/paper_ft/analysis/stretching_conditioning.json]
  - V1: kappa median 27.0; 0.238 / 0.0409 / 0.0518
  - V2: kappa median 26.2; 0.268 / 0.0301 / 0.0732
  - V3: kappa median 28.0; 0.232 / 0.0404 / 0.0457
  - V4: kappa median 28.7; 0.238 / 0.0403 / 0.0470
  - S1: kappa median 28.6; 0.251 / 0.0273 / 0.0717
  - S2: kappa median 27.3; 0.223 / 0.0247 / 0.0463

### Item 3: single-task ablations (means over V1-V4, S1, S2; teacher-forced and rollout as tab:ablation)

- FT (MT-GINO): E(u) grid 0.0550, E(omega) grid 0.0714, E(grad u) particles 0.0339; div 0/6; D90 0.125; e_ring(10) 0.134; VPT0.1 9.2 [scripts/evaluate_vortex.py -> .experiments/paper_ft/eval/all/metrics.json]
- S2CK (stages 1-2): E(u) grid 0.0535, E(omega) grid 0.0744, E(grad u) particles 0.0351; div 0/6; D90 0.140; e_ring(10) 0.112; VPT0.1 10.4 [scripts/evaluate_vortex.py -> .experiments/paper_ft/eval/stages12/metrics.json]
- grid-only (stages 1-2): E(u) grid 0.0432, E(omega) grid 0.0452 (no particle outputs, no dynamics) [scripts/evaluate_vortex.py -> .experiments/paper_ft/eval/retrain_grid_only/metrics.json]
- particle-only (stages 1-3): E(grad u) particles 0.0269; div 0/6; D90 0.160; e_ring(10) 0.145; VPT0.1 9.6 (grid head untrained) [scripts/evaluate_vortex.py -> .experiments/paper_ft/eval/retrain_particle_only_ft/metrics.json]
- seed 1 (FT pipeline): E(u) grid 0.0557, E(omega) grid 0.0685, E(grad u) particles 0.0343; div 0/6; D90 0.183; e_ring(10) 0.159; VPT0.1 8.3 [scripts/evaluate_vortex.py -> .experiments/paper_ft/eval/retrain_seed1_ft/metrics.json]
- seed 2 (FT pipeline): E(u) grid 0.0563, E(omega) grid 0.0686, E(grad u) particles 0.0333; div 0/6; D90 0.162; e_ring(10) 0.253; VPT0.1 7.8 [scripts/evaluate_vortex.py -> .experiments/paper_ft/eval/retrain_seed2_ft/metrics.json]
- grid-only vs FT, grid E(u) per case: -27%, -16%, -25%, -19%, -21%, -25% (mean -22%) [same metrics.json files]
- the single-task models were trained against the exact grid vorticity (after fix_grid_vorticity.py), the other rows against the FLOWVPM one; one seed each

### Item 4: learned Green's function (S1, S2 at frames 20, 60, 100, 140; 64 particles each)

- derivative: central finite differences, float64 model (torch.func.jvp unavailable: no forward-mode AD for grid_sampler_3d); step h vs h/10: 9.6e-05; exact formula vs FD 1.1e-10 [scripts/paper_ft/greens_function.py -> .experiments/paper_ft/analysis/greens_function.json]
- 314120 queries; skew defect median rho<3: 0.198, rho>=3: 0.758; radial profile learned/exact 0.962 / 0.189; transverse 0.080 / 0.489; state spread 0.013 / 0.062 [scripts/paper_ft/greens_function.py -> .experiments/paper_ft/analysis/greens_function.json]

| rho | skew defect | learned/exact (p10-p90) | transverse | state spread | sign flips |
|---|---|---|---|---|---|
| 0.25 | 0.255 | 1.007 (0.902-1.113) | 0.095 | 0.010 | 0.000 |
| 0.31 | 0.208 | 1.007 (0.920-1.096) | 0.080 | 0.010 | 0.000 |
| 0.38 | 0.175 | 1.002 (0.929-1.080) | 0.068 | 0.010 | 0.000 |
| 0.47 | 0.155 | 0.993 (0.927-1.066) | 0.060 | 0.010 | 0.000 |
| 0.57 | 0.150 | 0.984 (0.916-1.059) | 0.059 | 0.011 | 0.000 |
| 0.71 | 0.152 | 0.982 (0.910-1.063) | 0.061 | 0.012 | 0.000 |
| 0.87 | 0.155 | 0.984 (0.911-1.069) | 0.064 | 0.013 | 0.000 |
| 1.07 | 0.163 | 0.972 (0.898-1.063) | 0.069 | 0.015 | 0.000 |
| 1.32 | 0.191 | 0.939 (0.860-1.044) | 0.077 | 0.016 | 0.000 |
| 1.63 | 0.251 | 0.865 (0.766-0.993) | 0.091 | 0.017 | 0.000 |
| 2.00 | 0.371 | 0.691 (0.556-0.860) | 0.132 | 0.016 | 0.000 |
| 2.47 | 0.643 | 0.422 (0.257-0.594) | 0.294 | 0.016 | 0.000 |
| 3.04 | 0.836 | 0.234 (0.070-0.388) | 0.580 | 0.029 | 0.026 |
| 3.74 | 0.814 | 0.270 (0.130-0.409) | 0.466 | 0.032 | 0.004 |
| 4.61 | 0.740 | 0.300 (0.177-0.430) | 0.326 | 0.056 | 0.000 |
| 5.67 | 0.688 | 0.329 (0.184-0.485) | 0.277 | 0.083 | 0.000 |
| 6.99 | 0.688 | 0.324 (0.154-0.521) | 0.285 | 0.091 | 0.002 |
| 8.60 | 0.713 | 0.275 (0.114-0.487) | 0.371 | 0.064 | 0.010 |
| 10.60 | 0.766 | 0.185 (0.046-0.402) | 0.524 | 0.051 | 0.043 |
| 13.05 | 0.803 | 0.131 (-0.064-0.311) | 0.645 | 0.060 | 0.177 |
| 16.07 | 0.799 | 0.098 (-0.139-0.247) | 0.722 | 0.102 | 0.270 |
| 19.78 | 0.797 | 0.061 (-0.251-0.188) | 0.776 | 0.057 | 0.348 |
| 24.36 | 0.808 | 0.006 (-0.319-0.150) | 0.782 | 0.899 | 0.484 |
| 30.00 | 0.796 | -0.024 (-0.258-0.135) | 0.828 | 0.234 | 0.568 |

### Item 5: defects (V1-V4, S1, S2 at frames 20, 90, 160; 32^3 nodes)

- accuracy_u: median 0.0483, max 0.1646 (V2@160) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- accuracy_grad: median 0.5512, max 0.9066 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- superposition_own_u: median 0.1308, max 0.1784 (V2@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- superposition_own_grad: median 0.3495, max 0.8267 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- superposition_common_u: median 0.1535, max 0.2502 (V2@160) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- superposition_common_grad: median 0.3427, max 0.8376 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- homogeneity_-1_u: median 0.8489, max 0.9403 (V2@160) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- homogeneity_-1_grad: median 0.7062, max 1.6669 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- homogeneity_0.5_u: median 0.1285, max 0.2341 (V2@160) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- homogeneity_0.5_grad: median 0.3500, max 0.8477 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- homogeneity_2_u: median 0.1174, max 0.1367 (S1@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- homogeneity_2_grad: median 0.2241, max 0.4711 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- rotation_17_u: median 0.0328, max 0.0709 (V2@160) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- rotation_17_grad: median 0.2190, max 0.5243 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- rotation_45_u: median 0.0431, max 0.1181 (V2@160) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- rotation_45_grad: median 0.4199, max 0.9987 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- rotation_90_u: median 0.0389, max 0.1221 (V2@160) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- rotation_90_grad: median 0.5322, max 1.2624 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- rotation_90x_u: median 0.8984, max 0.9755 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- rotation_90x_grad: median 0.7385, max 1.4728 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]

### Item 6: near-field radial profile

- sum_c m_c a_c vs a*: relative L2 on rho in [0, 4] 0.226 (with the cut-off envelope 0.270); at rho = 0 -0.1378 vs -0.1989; at rho = 1 -0.0389 vs -0.0492 [scripts/paper_ft/nearfield_profile.py -> .experiments/paper_ft/analysis/nearfield_profile.json]
- unit check, one isolated particle: model code vs hand formula 6.5e-08; explicit near term / exact velocity at rho = 0.5, 1, 2: 0.758, 0.592, 0.169 (the decoder MLP supplies the rest: item 4 ratio near 1 for rho < 3) [scripts/paper_ft/nearfield_profile.py -> .experiments/paper_ft/analysis/nearfield_profile.json]
- mixing weights m_c = 0.0253, 0.1151, 0.0178, 0.0799

### Item 7a: linear probes of the latent (fit T1-T8, lambda on V1-V4, error on S1, S2)

- curl psi vs u (finite differences): 8.3e-08 [scripts/paper_ft/latent_probes.py -> .experiments/paper_ft/analysis/latent_probes.json]

| stage | omega | u | u_far | psi |
|---|---|---|---|---|
| h_0 | 0.540 | 0.704 | 0.885 | 0.639 |
| h_1 | 0.596 | 0.460 | 0.526 | 0.540 |
| h_2 | 0.631 | 0.406 | 0.446 | 0.624 |
| h_3 | 0.636 | 0.353 | 0.379 | 0.646 |
| h_4 | 0.660 | 0.295 | 0.215 | 0.572 |
| h_out | 0.634 | 0.283 | 0.211 | 0.625 |

### Item 7b: processor spectral response (Sec. 11.3; S2@60, E + eps s_c cos(2 pi m j / n_y), per-channel RMS s_c, eps = 0.001, modes m along y, n_y = 24, dy = 0.2435)

- gain slope over m = 1-10 (Biot-Savart multiplier: -1) [scripts/paper_ft/spectral_response.py -> .experiments/paper_ft/analysis/spectral_response.json]

| stage | slope | purity (median) | linearity defect (max) |
|---|---|---|---|
| h_0 | -0.000 | 1.00 | 5.2e-05 |
| h_1 | -0.006 | 0.94 | 4.2e-04 |
| h_2 | -0.012 | 0.86 | 6.2e-04 |
| h_3 | -0.023 | 0.75 | 8.4e-04 |
| h_4 | -0.029 | 0.75 | 1.1e-03 |
| out | -0.012 | 0.71 | 1.0e-03 |

| m | k | gain h_0 | gain h_1 | gain h_2 | gain h_3 | gain h_4 | gain out |
|---|---|---|---|---|---|---|---|
| 1 | 1.08 | 0.527 | 0.384 | 0.330 | 0.243 | 0.269 | 0.146 |
| 2 | 2.15 | 0.527 | 0.380 | 0.320 | 0.228 | 0.248 | 0.135 |
| 3 | 3.23 | 0.527 | 0.385 | 0.307 | 0.219 | 0.237 | 0.137 |
| 4 | 4.30 | 0.527 | 0.382 | 0.329 | 0.231 | 0.250 | 0.139 |
| 5 | 5.38 | 0.527 | 0.379 | 0.316 | 0.225 | 0.244 | 0.138 |
| 6 | 6.45 | 0.527 | 0.379 | 0.316 | 0.225 | 0.245 | 0.138 |
| 7 | 7.53 | 0.527 | 0.379 | 0.316 | 0.225 | 0.244 | 0.138 |
| 8 | 8.60 | 0.527 | 0.379 | 0.317 | 0.225 | 0.245 | 0.138 |
| 9 | 9.68 | 0.527 | 0.378 | 0.316 | 0.225 | 0.245 | 0.138 |
| 10 | 10.75 | 0.527 | 0.380 | 0.319 | 0.227 | 0.246 | 0.139 |
| 11 | 11.83 | 0.527 | 0.384 | 0.328 | 0.241 | 0.262 | 0.151 |
| 12 | 12.90 | 0.527 | 0.379 | 0.317 | 0.225 | 0.245 | 0.138 |

### Item 7b (supplementary): end-to-end response (S2@60, Gamma_p (1 + eps cos(k y_p)), eps = 0.02)

- particles: slope model -0.28 vs exact -0.25 (k in [0.5, 10.0]); transfer ratio median 0.891; rel. error median 0.187; linearity defect median 1.7e-03, max 5.2e-03 [scripts/paper_ft/spectral_response.py -> .experiments/paper_ft/analysis/spectral_response.json]
- grid: slope model -0.45 vs exact -0.38 (k in [0.5, 10.0]); transfer ratio median 0.832; rel. error median 0.349; linearity defect median 1.8e-03, max 2.9e-03 [scripts/paper_ft/spectral_response.py -> .experiments/paper_ft/analysis/spectral_response.json]

### Item 8a: one training step with a fixed box (24 x 24 x 70)

- GPU NVIDIA RTX 2000 Ada Generation (15.6 GiB) [scripts/paper_ft/fixed_box_memory.py -> .experiments/paper_ft/analysis/fixed_box_memory.json]
  - comoving_24x24x28, H = 6: fits, peak 9.41 GiB allocated (9.47 reserved), 2880 particles
  - comoving_24x24x28, H = 10: fits, peak 9.41 GiB allocated (9.47 reserved), 2880 particles
  - fixed_24x24x70_modes_12x12x14, H = 6: fits, peak 12.75 GiB allocated (12.87 reserved), 2880 particles
  - fixed_24x24x70_modes_12x12x14, H = 10: fits, peak 12.75 GiB allocated (12.87 reserved), 2880 particles
  - fixed_24x24x70_modes_12x12x35, H = 6: fits, peak 13.63 GiB allocated (13.71 reserved), 2880 particles
  - fixed_24x24x70_modes_12x12x35, H = 10: fits, peak 13.63 GiB allocated (13.71 reserved), 2880 particles

### Item 8d: hardware and wall times

- dysco-navier: NVIDIA RTX 2000 Ada Generation 16 GB, Intel Core i5-12400 (12 threads)
- dysco-euler: NVIDIA GeForce RTX 5070 Ti 16 GB, AMD Ryzen 9 9900X
- stages 1-2 training (vortex_gino_full): 1.56 h over 80 epochs (history.json, GPU not recorded) [.experiments/checkpoints/vortex_gino_full/history.json]
- stage 3 training (FT, vortex_gino_finetune): 2.62 h over 14 epochs (history.json, GPU not recorded) [.experiments/checkpoints/vortex_gino_finetune/history.json]
- per-run wall times with GPU: see 'Wall times' above [.experiments/paper_ft/wall_times.log]

## Numbers the text needs (figure-corrections brief)

Relative L2 errors as fractions unless marked %. In regime = V1-V4, S1, S2; test in regime = S1, S2; training = T1-T8. Paper model = FT (stage 3).

### Accuracy (teacher-forced)

- in-regime test (S1, S2) mean: E(u) 0.048, E(omega) 0.042; training (T1-T8, n=8) mean: E(u) 0.045, E(omega) 0.056 [.experiments/paper_ft/eval/all/metrics.json]
- S1 particles (case mean over frames): E(u) 0.025, E(grad u) 0.027, E(s) 0.072 [.experiments/paper_ft/eval/all/metrics.json]
- S2 particles (case mean over frames): E(u) 0.021, E(grad u) 0.025, E(s) 0.046 [.experiments/paper_ft/eval/all/metrics.json]
- S1+S2 particles pooled over all frames and particles (fig_parity): E(u) 0.024, E(grad u) 0.026, E(s) 0.061 -> the text's 0.024 / 0.026 / 0.061 are confirmed [.experiments/paper_ft/figures_v2/figure_numbers.json]
- E of the rate s computed from the predicted gradient (s = (Gamma . grad) u_pred), in-regime mean: 0.242; rate head: 0.056 [scripts/paper_ft/stretching_conditioning.py -> .experiments/paper_ft/analysis/stretching_conditioning.json]

### Rollouts (in regime, V1-V4, S1, S2; cut at the paper's window)

- pass-throughs matched: 14 of 14; first event time error mean 2.3%, largest 6.5% [.experiments/paper_ft/eval/all/metrics.json]
- window: first 120 saved intervals (t* <= 15.5 for these cases); median VPT_0.1 9.2 (1/6 not reached within the window, counted at 15.5), median VPT_0.25 12.1 (2/6 not reached) [.experiments/paper_ft/eval/all/metrics.json]
- per case VPT_0.1 / VPT_0.25: 9.9 / 11.7, 4.7 / 9.2, 9.1 / 12.1, 9.2 / 12.1, 6.7 / >=15.5, >=15.5 / >=15.5 (V1-V4, S1, S2)
- in-regime means: D_90 0.125, D_120 0.165; median core thickness ratio at interval 120 2.92 [.experiments/paper_ft/eval/all/metrics.json]
- diverged within the window: 0/6 in regime, 0/18 over all cases [.experiments/paper_ft/eval/all/metrics.json]
- stages 1-2 only (S2CK) vs paper model: median core ratio at interval 120 3.81 vs 2.92; median VPT_0.1 9.8 vs 9.2 [.experiments/paper_ft/eval/stages12/metrics.json] [.experiments/paper_ft/eval/all/metrics.json]
- fig_particles, t* = 11.7 (interval 90): predicted lower ring (ring 2) is one closed ring (1 connected piece(s) at link length 0.118 R0, largest azimuthal gap 4 deg); its core thickness ratio pred/true 1.17 (reference ring 1 piece(s)) [.experiments/paper_ft/figures_v2/figure_numbers.json]
- fig_rollout_fields: largest distance between predicted and reference core centres (y = 0 slice, both rings, 4 cores): t* 0.0: 0.001 R0, t* 3.9: 0.031 R0, t* 7.8: 0.056 R0, t* 11.7: 0.084 R0 -> within 0.1 R0 up to t* = 11.7 [.experiments/paper_ft/figures_v2/figure_numbers.json]

### Resolution and transfer

- E(u): V3 0.049, V4 (N = 5760) 0.048 [.experiments/paper_ft/eval/all/metrics.json]
- V3 vs V4 latent difference: median 0.26%, max 0.60% [.experiments/paper_ft/measurements/latents/superres.json]
- V3 vs V4 exact field difference: median 0.65%, max 2.00% [.experiments/paper_ft/measurements/latents/superres.json]
- E(u): T6 on 32^3 0.044, G1 on 64^3 0.045 [.experiments/paper_ft/eval/all/metrics.json]
- O4 e_ring at t* = 3.88 (end of the O4 trajectory): MT-GINO 0.133, exact operator 0.0017 [.experiments/paper_ft/eval/exact_sub2/metrics.json] [.experiments/paper_ft/eval/all/metrics.json]
- O1 E(u): first frame 0.153, last frame 0.197 [.experiments/paper_ft/eval/all/metrics.json]
- O3 E(u) mean 0.274 [.experiments/paper_ft/eval/all/metrics.json]

### Error amplification (windows)

- median e_ring after 60 intervals: MT-GINO 0.063, exact 0.0032 [.experiments/paper_ft/measurements/windows.json]
- fit e(n) = a (exp(lambda n) - 1) to the MT-GINO median over n = 1-60: lambda = 0.0043 per interval, a = 0.209 [.experiments/paper_ft/figures_v2/figure_numbers.json]

### Cost (per saved frame: evolve + reconstruct on 64^3 unless stated)

- crossover with GPU direct summation: N = 1834 (fixed sigma), 1913 (overlap-preserving) [.experiments/paper_ft/figures_v2/figure_numbers.json]
- largest common N = 92160: MT-GINO 15.76 s (fixed sigma; overlap-preserving 1.44 s), direct 27.39 s [.experiments/paper_ft/measurements/timing.json]
- largest N with direct and overlap-preserving MT-GINO: N = 184320: MT-GINO 3.16 s, direct 101.34 s (32x) [.experiments/paper_ft/measurements/timing.json]
- fig_cost (b), M = 32768 (32^3), N = 5760: MT-GINO 0.133 s, direct 0.124 s (0.9x) [.experiments/paper_ft/measurements/timing.json]
- fig_cost (b), M = 2097152 (128^3), N = 5760: MT-GINO 0.271 s, direct 2.157 s (7.9x) [.experiments/paper_ft/measurements/timing.json]
- GPU: NVIDIA GeForce RTX 5070 Ti [.experiments/paper_ft/measurements/timing.json]
- FMM (FLOWVPM, CPU) per frame at N = 2880: 7.23 s; CPU AMD Ryzen 9 9900X 12-Core Processor, 24 threads [.experiments/paper_ft/measurements/timing_fmm.json]

### Interpretation (probe errors on S1, S2)

- u_far probe error after lifting 0.885, in the latent field 0.211; u 0.704 -> 0.283 [scripts/paper_ft/latent_probes.py -> .experiments/paper_ft/analysis/latent_probes.json]
- omega probe error range over lift, layers 1-4 and latent: 0.540-0.660 [scripts/paper_ft/latent_probes.py -> .experiments/paper_ft/analysis/latent_probes.json]
- psi probe error range over lift, layers 1-4 and latent: 0.540-0.646 [scripts/paper_ft/latent_probes.py -> .experiments/paper_ft/analysis/latent_probes.json]
- Green's function (median over r/sigma bins): skew defect 0.552 (r < r_c 0.198, r >= r_c 0.758); transverse part 0.181 (r < r_c 0.080, r >= r_c 0.489); state variation 0.023 [scripts/paper_ft/greens_function.py -> .experiments/paper_ft/analysis/greens_function.json]
- spectral slope (particles): MT-GINO -0.282, exact -0.251 [scripts/paper_ft/spectral_response.py -> .experiments/paper_ft/analysis/spectral_response.json]
- spectral slope (grid): MT-GINO -0.446, exact -0.375 [scripts/paper_ft/spectral_response.py -> .experiments/paper_ft/analysis/spectral_response.json]
- defect accuracy_u: median 0.048, max 0.165 (V2@160) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- defect accuracy_grad: median 0.551, max 0.907 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- defect superposition_own_u: median 0.131, max 0.178 (V2@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- defect superposition_own_grad: median 0.350, max 0.827 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- defect superposition_common_u: median 0.154, max 0.250 (V2@160) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- defect superposition_common_grad: median 0.343, max 0.838 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- defect homogeneity_-1_u: median 0.849, max 0.940 (V2@160) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- defect homogeneity_-1_grad: median 0.706, max 1.667 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- defect homogeneity_0.5_u: median 0.128, max 0.234 (V2@160) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- defect homogeneity_0.5_grad: median 0.350, max 0.848 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- defect homogeneity_2_u: median 0.117, max 0.137 (S1@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- defect homogeneity_2_grad: median 0.224, max 0.471 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- defect rotation_17_u: median 0.033, max 0.071 (V2@160) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- defect rotation_17_grad: median 0.219, max 0.524 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- defect rotation_45_u: median 0.043, max 0.118 (V2@160) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- defect rotation_45_grad: median 0.420, max 0.999 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- defect rotation_90_u: median 0.039, max 0.122 (V2@160) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- defect rotation_90_grad: median 0.532, max 1.262 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- defect rotation_90x_u: median 0.898, max 0.976 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
- defect rotation_90x_grad: median 0.739, max 1.473 (V3@90) [scripts/paper_ft/defects.py -> .experiments/paper_ft/analysis/defects.json]
