# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/vortex_gino_finetune/best_model.pt` (epoch 13), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (0) training cases | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|---|
| TF grid velocity relL2 | 0.04531 | 0.05863 | 0.04772 | 0.3382 |
| TF grid vorticity relL2 | 0.05603 | 0.08608 | 0.04208 | 0.665 |
| TF velocity error share: vortex region | 0.03698 | 0.04545 | 0.03685 | 0.2836 |
| TF velocity error share: far field | 0.02581 | 0.03566 | 0.03002 | 0.1738 |
| TF particle velocity relL2 | 0.02282 | 0.02703 | 0.02339 | 0.1969 |
| TF particle velocity-gradient relL2 | 0.03238 | 0.03792 | 0.026 | 0.2146 |
| TF particle circulation-rate relL2 | 0.06021 | 0.05445 | 0.05902 | 0.504 |
| rollout steps completed | 180 | 180 | 180 | 180 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (0) training cases  (8 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0235 | 0.0331 | 0.0637 | 0.117 | 0.238 |
| persistence baseline: set distance / R0 | 0.984 | 2.18 | 3.64 | 5.06 | 7.97 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0844 | 0.0964 | 0.134 | 0.211 | 0.411 |
| ring centroid \|Δz\|  [length] | 0.0146 | 0.0281 | 0.0719 | 0.137 | 0.212 |
| ring radius \|ΔR\|  [length] | 0.00571 | 0.0104 | 0.0145 | 0.0402 | 0.139 |
| core-thickness ratio pred/true | 0.963 | 0.991 | 1.22 | 1.91 | 9.31 |
| core thickness, prediction  [length] | 0.0657 | 0.0677 | 0.0825 | 0.121 | 0.238 |
| core thickness, truth  [length] | 0.0682 | 0.0683 | 0.068 | 0.065 | 0.0505 |
| ring asymmetry, prediction  [length] | 0.00539 | 0.0123 | 0.0319 | 0.0611 | 0.136 |
| ring asymmetry, truth  [length] | 3.05e-05 | 4.28e-05 | 0.000102 | 0.000245 | 0.000455 |
| ring axis offset, prediction  [length] | 0.00474 | 0.0161 | 0.0355 | 0.0898 | 0.246 |
| rollout grid velocity relL2 | 0.0912 | 0.141 | 0.315 | 0.505 | 0.795 |
| rollout grid vorticity relL2 | 0.283 | 0.42 | 1.31 | 7.16 | 3.44 |
| centred linear-impulse drift vs truth | 0.00569 | 0.00765 | 0.022 | 0.055 | 0.154 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 5.53e-09 | 7.31e-09 | 9.28e-09 | 9.84e-09 | 1.04e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.03 | 0.0775 | 0.164 | 0.192 | 0.302 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0784 | 0.146 | 0.278 | 0.354 | 0.539 |
| ring centroid \|Δz\|  [length] | 0.0257 | 0.0768 | 0.189 | 0.235 | 0.254 |
| ring radius \|ΔR\|  [length] | 0.0114 | 0.0383 | 0.0864 | 0.124 | 0.188 |
| core-thickness ratio pred/true | 0.985 | 1.18 | 2.28 | 2.72 | 5.78 |
| core thickness, prediction  [length] | 0.0661 | 0.079 | 0.148 | 0.174 | 0.326 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.00917 | 0.028 | 0.0853 | 0.0842 | 0.157 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.00891 | 0.051 | 0.13 | 0.115 | 0.401 |
| rollout grid velocity relL2 | 0.195 | 0.437 | 0.588 | 0.731 | 0.875 |
| rollout grid vorticity relL2 | 0.396 | 1.03 | 4.65 | 2.82 | 8.41 |
| centred linear-impulse drift vs truth | 0.0199 | 0.0317 | 0.0646 | 0.101 | 0.247 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 8.62e-09 | 1.11e-08 | 1.09e-08 | 1.19e-08 | 1.72e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.026 | 0.0572 | 0.0467 | 0.11 | 0.367 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0788 | 0.125 | 0.104 | 0.176 | 0.583 |
| ring centroid \|Δz\|  [length] | 0.018 | 0.07 | 0.0231 | 0.0575 | 0.383 |
| ring radius \|ΔR\|  [length] | 0.0116 | 0.00987 | 0.0272 | 0.0359 | 0.189 |
| core-thickness ratio pred/true | 0.968 | 0.956 | 1.15 | 2.21 | 6.45 |
| core thickness, prediction  [length] | 0.067 | 0.0675 | 0.0719 | 0.139 | 0.331 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.00712 | 0.0117 | 0.0303 | 0.094 | 0.233 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.00579 | 0.0259 | 0.0402 | 0.136 | 0.319 |
| rollout grid velocity relL2 | 0.109 | 0.251 | 0.296 | 0.605 | 0.838 |
| rollout grid vorticity relL2 | 0.175 | 0.695 | 0.481 | 1.46 | 1.3 |
| centred linear-impulse drift vs truth | 0.00904 | 0.0164 | 0.0188 | 0.0359 | 0.134 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 3e-09 | 2.83e-09 | 8.69e-09 | 5.97e-09 | 1.47e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.255 | 0.543 | 0.805 | 1.03 | 1.47 |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.362 | 0.696 | 1.01 | 1.31 | 1.88 |
| ring centroid \|Δz\|  [length] | 0.331 | 0.62 | 0.907 | 1.2 | 1.79 |
| ring radius \|ΔR\|  [length] | 0.0518 | 0.0996 | 0.141 | 0.175 | 0.261 |
| core-thickness ratio pred/true | 1.96 | 3.24 | 4.34 | 5.44 | 8.35 |
| core thickness, prediction  [length] | 0.17 | 0.259 | 0.325 | 0.401 | 0.608 |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.095 | 0.157 | 0.196 | 0.222 | 0.267 |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.118 | 0.259 | 0.385 | 0.459 | 0.42 |
| rollout grid velocity relL2 | 0.742 | 0.913 | 0.907 | 0.925 | 1.05 |
| rollout grid vorticity relL2 | 4.43 | 1.94 | 2.29 | 1.17 | 6.11 |
| centred linear-impulse drift vs truth | 0.264 | 0.377 | 0.395 | 0.415 | 0.451 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 6.97e-09 | 1.01e-08 | 1.35e-08 | 1.88e-08 | 2.04e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| isolated_N320_g20p000_sigma0p080 | train | 0.018 [1.13] | 0.044 [3.51] | 0.430 [7.23] | 0.95 | 1.48 | 42.90 | 0.048 | 0.260 | 0.926 |
| leapfrog_N160_d0p750_g0p500 | train | 0.024 [0.74] | 0.059 [3.62] | 0.254 [7.72] | 1.02 | 1.20 | 3.76 | 0.067 | 0.413 | 0.913 |
| leapfrog_N160_d1p000_g0p750 | train | 0.024 [1.08] | 0.051 [3.86] | 0.169 [8.11] | 0.95 | 1.12 | 4.99 | 0.084 | 0.244 | 0.610 |
| leapfrog_N160_d2p000_g1p000 | train | 0.023 [0.91] | 0.044 [3.29] | 0.170 [7.63] | 0.94 | 1.03 | 7.49 | 0.089 | 0.246 | 0.738 |
| leapfrog_N320_d0p750_g0p750 | train | 0.023 [1.04] | 0.159 [4.18] | 0.259 [8.82] | 0.98 | 1.88 | 3.61 | 0.093 | 0.564 | 0.945 |
| leapfrog_N320_d1p000_g0p500 | train | 0.030 [0.81] | 0.030 [2.77] | 0.168 [7.07] | 1.01 | 1.09 | 3.11 | 0.143 | 0.089 | 0.672 |
| leapfrog_N320_d1p000_g1p000 | train | 0.023 [1.35] | 0.081 [4.60] | 0.308 [9.41] | 0.91 | 0.98 | 5.98 | 0.070 | 0.527 | 0.825 |
| leapfrog_N320_d1p250_g0p750 | train | 0.024 [0.82] | 0.041 [3.26] | 0.146 [7.75] | 0.95 | 1.01 | 2.65 | 0.136 | 0.178 | 0.731 |
| leapfrog_N160_d0p750_g0p750 | val | 0.024 [1.04] | 0.169 [4.18] | 0.322 [8.80] | 0.98 | 1.97 | 4.46 | 0.099 | 0.571 | 0.957 |
| leapfrog_N160_d2p000_g0p500 | val | 0.052 [0.77] | 0.209 [2.37] | 0.364 [4.81] | 1.01 | 1.37 | 1.99 | 0.517 | 0.704 | 0.982 |
| leapfrog_N320_d0p750_g1p000 | val | 0.023 [1.33] | 0.141 [4.91] | 0.290 [10.22] | 0.98 | 2.90 | 7.95 | 0.078 | 0.439 | 0.889 |
| leapfrog_N640_d0p750_g1p000 | val | 0.022 [1.33] | 0.137 [4.91] | 0.233 [10.21] | 0.98 | 2.87 | 8.72 | 0.086 | 0.637 | 0.672 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.030 [0.71] | 0.053 [3.91] | 0.375 [8.68] | 0.96 | 1.09 | 5.15 | 0.131 | 0.311 | 0.734 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.022 [0.93] | 0.041 [4.00] | 0.360 [8.78] | 0.98 | 1.21 | 7.76 | 0.087 | 0.280 | 0.942 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.702 [1.09] | 2.199 [3.39] | 4.585 [6.88] | 4.14 | 12.17 | 22.81 | 1.039 | 1.057 | 1.071 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.059 [0.72] | 0.273 [1.62] | 0.328 [3.34] | 1.15 | 1.81 | 2.88 | 0.574 | 0.965 | 1.082 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.194 [0.53] | 0.641 [1.89] | 0.785 [3.94] | 1.59 | 2.20 | 6.84 | 0.857 | 1.071 | 1.084 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.023 [1.35] | 0.077 [4.59] | 0.307 [9.40] | 0.91 | 0.98 | 5.95 | 0.078 | 0.391 | 0.982 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.065 [0.23] | 0.107 [0.78] | 0.165 [1.64] | 0.96 | 1.16 | 0.86 | 0.499 | 0.536 | 0.974 |

## Cases per group

* (0) training cases: isolated_N320_g20p000_sigma0p080, leapfrog_N160_d0p750_g0p500, leapfrog_N160_d1p000_g0p750, leapfrog_N160_d2p000_g1p000, leapfrog_N320_d0p750_g0p750, leapfrog_N320_d1p000_g0p500, leapfrog_N320_d1p000_g1p000, leapfrog_N320_d1p250_g0p750
* (a) validation cases: leapfrog_N160_d0p750_g0p750, leapfrog_N160_d2p000_g0p500, leapfrog_N320_d0p750_g1p000, leapfrog_N640_d0p750_g1p000
* (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000): leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000
* (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*): test_outside_regime__free_pair_N320_sep5p000_gm1p000, test_outside_regime__leapfrog_N320_d2p500_g0p250, test_outside_regime__toroidal_R1p500_g20p000_dx0p500, test_temporal_sr__perturbed_N320_amp0p100_mode3

Excluded from the group means above (still in the per-case table, metrics.json and summary.csv):
* test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000: seen IC: field super-resolution check only (same initial condition as the training case leapfrog_N320_d1p000_g1p000; only the output grid is finer)

## What the metrics mean

* **TF grid velocity relL2** (`tf_u_rel_l2`): error of the velocity field decoded from the TRUE particles, relative to the field's size (0 = perfect, 1 = as large as the field itself).
* **TF grid vorticity relL2** (`tf_w_rel_l2`): same for the vorticity (curl of the predicted velocity gradient); harder than velocity because vorticity is concentrated in thin cores.
* **TF velocity error share: vortex region** (`tf_u_err_vortex_frac_of_total`): part of the full-grid velocity relL2 that comes from the 5% of nodes with the strongest vorticity.
* **TF velocity error share: far field** (`tf_u_err_far_frac_of_total`): part of the full-grid velocity relL2 that comes from the remaining 95% of nodes (squares of the two shares add up to the square of the full relL2).
* **TF particle velocity relL2** (`tf_particle_u_rel_l2`): error of the velocity the model predicts AT the particles, which is what moves them in a rollout.
* **TF particle velocity-gradient relL2** (`tf_particle_J_rel_l2`): error of the predicted velocity gradient at the particles (includes the self-induced term).
* **TF particle circulation-rate relL2** (`tf_particle_gamma_rate_rel_l2`): error of the predicted rate of change of each particle's circulation (vortex stretching), which drives the circulation in a rollout.
* **rollout steps completed** (`rollout_steps_completed`): how many saved-frame intervals the model was rolled out before stopping or diverging.
* **set distance / R0** (`h<step>_set_dist_over_R`): PRIMARY position metric: identity-free distance between the predicted and the true particle clouds (symmetric mean nearest-neighbour / chamfer distance) in units of the initial ring radius R0; 0.05 = the clouds are on average 5% of a ring radius apart.
* **persistence baseline: set distance / R0** (`h<step>_persist_set_dist_over_R`): the same set distance if the particles had simply stayed where they started; the model must be well below this.
* **particle-identity error / R0 (includes intra-core orbital phase)** (`h<step>_identity_err_over_R`): mean distance between each predicted particle and the SAME particle in the truth; particles orbit inside the vortex core, so a slightly wrong orbital phase inflates this number although the vorticity distribution is almost unchanged -- read the set distance instead.
* **ring centroid |Δz|  [length]** (`h<step>_ring_z_err`): error of the rings' axial positions (circulation-weighted centroids, mean over rings): did the rings travel the right distance / leapfrog at the right time.
* **ring radius |ΔR|  [length]** (`h<step>_ring_R_err`): error of the ring radii about each ring's own axis (mean over rings).
* **core-thickness ratio pred/true** (`h<step>_core_ratio`): predicted / true vortex core thickness (rms distance of a ring's particles from its core circle), mean over rings; 1 = correct, > 1 = the predicted cores have thickened (smeared vorticity).
* **core thickness, prediction  [length]** (`h<step>_core_pred`): predicted core thickness, mean over rings.
* **core thickness, truth  [length]** (`h<step>_core_true`): true core thickness, mean over rings.
* **ring asymmetry, prediction  [length]** (`h<step>_asym_pred`): amplitude of the azimuthal Fourier modes 1-6 of the particles' radial and axial displacement, mean over rings; 0 for an axisymmetric ring (compare with the truth below).
* **ring asymmetry, truth  [length]** (`h<step>_asym_true`): the same for the truth (~0 for the axisymmetric leapfrogging rings, nonzero for the perturbed ring).
* **ring axis offset, prediction  [length]** (`h<step>_axis_offset_pred`): distance of the ring centre from the ring's initial axis (drift off axis), mean over rings; truth ~0.
* **rollout grid velocity relL2** (`h<step>_field_u_rel_l2`): velocity-field error when the field is decoded from the model's OWN rolled-out particles.
* **rollout grid vorticity relL2** (`h<step>_field_w_rel_l2`): the same for the vorticity field.
* **centred linear-impulse drift vs truth** (`h<step>_impulse_drift`): |I_pred - I_true| / Σ_rings |I_ring| with the impulse I = ½ Σ (x - c) × Γ taken about each state's own circulation centroid c (origin-independent; the impulse of an inviscid flow is conserved).
* **net circulation |ΣΓ|/Σ|Γ|, prediction** (`h<step>_net_circ_pred`): conservation check: the vector sum of all particle circulations relative to their magnitudes; 0 for closed vortex rings (truth ~1e-4); a nonzero value means the rings no longer close.
* **rollout diverged by this step (fraction of cases)** (`h<step>_diverged`): share of rollouts that blew up before this step (non-finite values, Σ|Γ| off its start value by > 50% or ring spread > 3x its start value); the other metrics are averaged over the remaining cases only.
* R0 = largest initial ring radius of the case (circulation-weighted, about the ring's own axis).
