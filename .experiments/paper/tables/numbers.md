# Numbers for the [X] placeholders and the quoted values

Source evaluation: `.experiments/paper/eval/all` (checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/runs/vortex_gino_full/best_model.pt`, epoch 80).

## E39 Results (teacher-forced)

- training: grid u 0.044, grid w 0.053, particle u 0.023, particle grad u 0.033, rate 0.063
- validation: grid u 0.057, grid w 0.077, particle u 0.027, particle grad u 0.039, rate 0.059
- test (in regime): grid u 0.047, grid w 0.044, particle u 0.023, particle grad u 0.027, rate 0.063
- test (out of regime): grid u 0.343, grid w 0.606, particle u 0.208, particle grad u 0.201, rate 0.577
- test ($64^3$ grid): grid u 0.045, grid w 0.041, particle u 0.022, particle grad u 0.029, rate 0.055
- velocity error share, val + in-regime test: 5% strongest-vorticity nodes 0.039, far field 0.036
- S1: projection ratio (u_amp) 1.000, min correlation 0.9982
- S2: projection ratio (u_amp) 0.995, min correlation 0.9988

## E39 Results (rollouts; validation + in-regime test = V1-V4, S1, S2)

- e_x at t*=5: 0.09--0.13; at the end: 0.74--2.01; persistence at the end: 6.08--10.53
- e_ring at t*=10: 0.028--0.176; VPT_0.1: 6.1--14.1; VPT_0.25: 12.4--20.1
- sum|Gamma| drift at t*=10: 0.014--0.029; at the end: 0.001--0.229
- impulse drift at t*=10 (centred): 0.019--0.078; origin-based: 0.049--0.248; truth changes by 0.0001--0.0005
- pass-through events predicted: 19 of 20; first event relative time error mean 2.0%, max 5.8%
- diverged: 0/6

## E42 Super-resolution

- V3 vs V4 predicted ring states: max |dz| 0.007 R0 and max |dR| 0.003 R0 up to t*=10; over the whole rollout 0.319 / 0.296 R0
- V3 vs V4 relative difference, exact_field: median 0.65%, max 2.00%
- V3 vs V4 relative difference, decoded_field: median 0.79%, max 2.33%
- V3 vs V4 relative difference, latent: median 0.28%, max 0.62%
- V3 vs V4 relative difference, encoder_grid: median 0.44%, max 1.00%
- T6 (32^3) vs G1 (64^3) grid u: 0.043 vs 0.045; grid w 0.041 vs 0.041

## E44a Error amplification

- exact operator, 2 RK4 substeps: e_x at the end 0.079--0.091 (mean 0.085); e_ring(10) 0.004--0.009; max e_ring over the trajectory 0.057
- exact operator, 4 RK4 substeps: e_x at the end 0.086--0.191 (mean 0.124); e_ring(10) 0.006--0.013; max e_ring over the trajectory 0.185
- exact operator, 8 RK4 substeps: e_x at the end 0.086--0.193 (mean 0.125); e_ring(10) 0.006--0.013; max e_ring over the trajectory 0.188
- impulse projection (origin-based impulse; diverged 5/6): VPT_0.1 10.4 -> 9.4; impulse drift at t*=10 0.049--0.248 -> 0.000--0.000; e_x(10) 0.21 -> 0.23
- impulse and net-circulation projection (origin-based impulse; diverged 2/6): VPT_0.1 10.4 -> 10.7; impulse drift at t*=10 0.049--0.248 -> 0.000--0.000; e_x(10) 0.21 -> 0.22
- windows (model, n=132): median e_x after 60 intervals 0.136, median e_ring 0.074
- windows (exact, n=132): median e_x after 60 intervals 0.058, median e_ring 0.003

## E41 Time complexity / E38 hyper-parameters

- GPU (MT-GINO, direct summation): NVIDIA GeForce RTX 5070 Ti; parameters: 19,462,953
- CPU (FLOWVPM FMM): AMD Ryzen 9 9900X 12-Core Processor, 24 Julia threads; p=6, ncrit=60, theta=0.3, shrink_recenter, autotune p/ncrit on, rho/sigma=1

### Per saved frame (headline): evolve the particles over dt = 0.0129483 AND reconstruct (u, grad u) on a 64^3 grid
- MT-GINO: model.step (2 RK4 substeps, relaxation, residual) + grid decode; direct and FMM: FLOWVPM scheme, 4 RK3 steps with relaxation = 16 evaluations at the particles + 1 at the grid

| N | MT-GINO, overlap | MT-GINO, fixed | direct (GPU) | FMM, overlap | FMM, fixed |
|---|---|---|---|---|---|
| 1440 | 613.0 ms | 607.5 ms | 73.9 ms | 5.95 s | 5.98 s |
| 2880 | 410.5 ms | 415.3 ms | 149.4 ms | 7.14 s | 7.25 s |
| 5760 | 274.5 ms | 300.2 ms | 350.1 ms | 5.87 s | 6.27 s |
| 11520 | 260.4 ms | 400.4 ms | 870.0 ms | 6.44 s | 7.04 s |
| 23040 | 349.0 ms | 1.12 s | 2.45 s | 7.14 s | 9.07 s |
| 46080 | 667.8 ms | 4.08 s | 7.81 s | 10.23 s | 13.16 s |
| 92160 | 1.44 s | 15.92 s | 27.38 s | 17.98 s | 26.08 s |
| 184320 | 3.16 s | 63.12 s | 101.33 s | 44.23 s | 71.62 s |
| 368640 | 6.75 s | -- | -- | 121.94 s | -- |

| frame, grid (N=5760) | MT-GINO | direct (GPU) | FMM |
|---|---|---|---|
| 32^3 | 152.8 ms | 124.2 ms | 1.06 s |
| 64^3 | 301.6 ms | 349.9 ms | 6.30 s |
| 96^3 | 702.3 ms | 962.4 ms | 34.40 s |
| 128^3 | 1.27 s | 2.16 s | 76.00 s |

### Breakdown: one (u, grad u) evaluation at the particles, and field reconstruction alone

| N | MT-GINO, overlap | MT-GINO, fixed | direct (GPU) | FMM, overlap | FMM, fixed |
|---|---|---|---|---|---|
| 1440 | 6.9 ms | 6.9 ms | 0.3 ms | 27.6 ms | 27.0 ms |
| 2880 | 10.7 ms | 7.9 ms | 1.3 ms | 98.8 ms | 107.3 ms |
| 5760 | 13.6 ms | 13.3 ms | 5.8 ms | 24.7 ms | 78.0 ms |
| 11520 | 20.7 ms | 34.9 ms | 22.5 ms | 52.8 ms | 89.9 ms |
| 23040 | 37.4 ms | 126.2 ms | 89.7 ms | 100.6 ms | 150.0 ms |
| 46080 | 79.0 ms | 484.0 ms | 360.1 ms | 258.2 ms | 366.7 ms |
| 92160 | 176.0 ms | 1.93 s | 1.45 s | 690.1 ms | 1.04 s |
| 184320 | 387.3 ms | 7.75 s | 5.82 s | 2.15 s | 3.60 s |
| 368640 | 831.6 ms | 31.45 s | 24.64 s | 6.63 s | 12.60 s |

| field grid (N=5760) | MT-GINO | direct (GPU) | FMM |
|---|---|---|---|
| 32^3 | 11.3 ms | 32.3 ms | 585.4 ms |
| 64^3 | 26.7 ms | 258.1 ms | 5.73 s |
| 96^3 | 70.6 ms | 870.7 ms | 33.78 s |
| 128^3 | 152.9 ms | 2.06 s | 75.32 s |

- FMM accuracy vs FLOWVPM direct summation (relative L2, u / grad u): fixed_sigma N=1440: 1.0e-15 / 9.6e-16; fixed_sigma N=2880: 1.5e-15 / 1.4e-15; fixed_sigma N=5760: 2.1e-15 / 2.0e-15; fixed_sigma N=11520: 2.0e-05 / 3.5e-05; overlap_preserving N=1440: 1.0e-15 / 9.6e-16; overlap_preserving N=2880: 1.0e-04 / 1.3e-04; overlap_preserving N=5760: 6.1e-06 / 9.7e-06; overlap_preserving N=11520: 1.3e-05 / 2.7e-05
- training wall time: 1.6 h over 80 epochs (epoch time incl. validation)
