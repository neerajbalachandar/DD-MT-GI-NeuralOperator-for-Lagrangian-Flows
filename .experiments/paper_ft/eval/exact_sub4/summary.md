# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/vortex_gino_finetune/best_model.pt` (epoch 13), integrator rk4 with 4 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (0) training cases | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|---|
| TF grid velocity relL2 | 0 | 1.571e-08 | 0 | 1.564e-08 |
| TF grid vorticity relL2 | 6.118e-06 | 4.37e-06 | 2.405e-06 | 1.234e-05 |
| TF velocity error share: vortex region | 0 | 1.477e-08 | 0 | 1.475e-08 |
| TF velocity error share: far field | 0 | 5.302e-09 | 0 | 5.167e-09 |
| TF particle velocity relL2 | 0.00115 | 0.0008995 | 0.001427 | 0.0008937 |
| TF particle velocity-gradient relL2 | 0.001234 | 0.001138 | 0.001666 | 0.0009438 |
| TF particle circulation-rate relL2 | 0.01891 | 0.01335 | 0.01854 | 0.01532 |
| rollout steps completed | 180 | 180 | 180 | 180 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (0) training cases  (8 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0178 | 0.0194 | 0.0255 | 0.0295 | 0.0521 |
| persistence baseline: set distance / R0 | 0.984 | 2.18 | 3.64 | 5.06 | 7.97 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0294 | 0.0808 | 0.0835 | 0.0918 | 0.112 |
| ring centroid \|Δz\|  [length] | 0.00138 | 0.00508 | 0.0149 | 0.0266 | 0.0709 |
| ring radius \|ΔR\|  [length] | 0.000225 | 0.000798 | 0.00338 | 0.00536 | 0.0137 |
| core-thickness ratio pred/true | 1.02 | 1.04 | 1.07 | 1.12 | 2.36 |
| core thickness, prediction  [length] | 0.0693 | 0.0708 | 0.0725 | 0.0722 | 0.0708 |
| core thickness, truth  [length] | 0.0682 | 0.0683 | 0.068 | 0.065 | 0.0505 |
| ring asymmetry, prediction  [length] | 5.54e-07 | 6.73e-07 | 9.71e-06 | 0.000251 | 0.000986 |
| ring asymmetry, truth  [length] | 3.05e-05 | 4.28e-05 | 0.000102 | 0.000245 | 0.000455 |
| ring axis offset, prediction  [length] | 7.66e-07 | 1.19e-06 | 3.98e-06 | 0.000225 | 0.00123 |
| rollout grid velocity relL2 | 0.011 | 0.0337 | 0.075 | 0.114 | 0.27 |
| rollout grid vorticity relL2 | 0.106 | 0.24 | 0.265 | 0.626 | 1.24 |
| centred linear-impulse drift vs truth | 0.000121 | 0.000335 | 0.000405 | 0.000621 | 0.00159 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 5.64e-08 | 5.28e-08 | 6.49e-08 | 6.33e-08 | 5.99e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0157 | 0.0201 | 0.0222 | 0.0285 | 0.0472 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0291 | 0.0944 | 0.0732 | 0.0833 | 0.11 |
| ring centroid \|Δz\|  [length] | 0.00113 | 0.00558 | 0.0123 | 0.0253 | 0.0656 |
| ring radius \|ΔR\|  [length] | 0.000146 | 0.00214 | 0.00427 | 0.00678 | 0.0153 |
| core-thickness ratio pred/true | 1.02 | 1.04 | 1.07 | 1.1 | 1.22 |
| core thickness, prediction  [length] | 0.0682 | 0.0705 | 0.0698 | 0.0702 | 0.0693 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 4.65e-07 | 6.31e-07 | 1.42e-05 | 0.000144 | 0.000512 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 5.1e-07 | 3.26e-07 | 5.1e-06 | 0.000123 | 0.000424 |
| rollout grid velocity relL2 | 0.0119 | 0.0296 | 0.0619 | 0.0997 | 0.32 |
| rollout grid vorticity relL2 | 0.0637 | 0.15 | 0.267 | 0.34 | 13 |
| centred linear-impulse drift vs truth | 0.000142 | 0.000258 | 0.000276 | 0.000364 | 0.000881 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 5.4e-08 | 7.38e-08 | 9.12e-08 | 9.51e-08 | 9.61e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.023 | 0.0232 | 0.0252 | 0.038 | 0.0897 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.04 | 0.106 | 0.0875 | 0.1 | 0.153 |
| ring centroid \|Δz\|  [length] | 0.00189 | 0.00971 | 0.0143 | 0.0445 | 0.12 |
| ring radius \|ΔR\|  [length] | 0.000242 | 0.00161 | 0.0038 | 0.00664 | 0.0389 |
| core-thickness ratio pred/true | 1.02 | 1.06 | 1.11 | 1.17 | 1.42 |
| core thickness, prediction  [length] | 0.0705 | 0.0732 | 0.0693 | 0.071 | 0.071 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 3.32e-07 | 4.19e-07 | 3.12e-06 | 0.000242 | 0.0006 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 2.92e-07 | 8.1e-07 | 1.93e-06 | 8.61e-05 | 0.000469 |
| rollout grid velocity relL2 | 0.00803 | 0.0673 | 0.0787 | 0.175 | 0.44 |
| rollout grid vorticity relL2 | 0.0574 | 0.18 | 0.13 | 0.208 | 0.565 |
| centred linear-impulse drift vs truth | 5.67e-05 | 0.000146 | 0.000192 | 0.000463 | 0.00134 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 3.23e-08 | 5.07e-08 | 2.62e-08 | 3.61e-08 | 3.76e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.00897 | 0.0118 | 0.0188 | 0.0211 | 0.0268 |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0153 | 0.0497 | 0.0375 | 0.0702 | 0.0943 |
| ring centroid \|Δz\|  [length] | 0.000562 | 0.0024 | 0.00545 | 0.00967 | 0.0253 |
| ring radius \|ΔR\|  [length] | 3.88e-05 | 0.000274 | 0.000936 | 0.000276 | 0.000732 |
| core-thickness ratio pred/true | 1.01 | 1.02 | 1.03 | 1.05 | 1.11 |
| core thickness, prediction  [length] | 0.0951 | 0.0946 | 0.092 | 0.0904 | 0.0904 |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0133 | 0.0132 | 0.0108 | 0.00846 | 0.00863 |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.000752 | 0.00157 | 0.00199 | 0.00217 | 0.0025 |
| rollout grid velocity relL2 | 0.00557 | 0.0118 | 0.04 | 0.0401 | 0.0872 |
| rollout grid vorticity relL2 | 0.0547 | 0.0736 | 0.113 | 0.148 | 0.424 |
| centred linear-impulse drift vs truth | 6e-05 | 0.000135 | 0.000235 | 0.000462 | 0.000771 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 7.79e-08 | 1.01e-07 | 6.5e-08 | 7.59e-08 | 6.82e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| isolated_N320_g20p000_sigma0p080 | train | 0.018 [1.13] | 0.022 [3.51] | 0.119 [7.23] | 1.03 | 1.12 | 8.67 | 0.014 | 0.073 | 0.519 |
| leapfrog_N160_d0p750_g0p500 | train | 0.013 [0.74] | 0.022 [3.62] | 0.039 [7.72] | 1.01 | 1.05 | 1.21 | 0.003 | 0.037 | 0.352 |
| leapfrog_N160_d1p000_g0p750 | train | 0.019 [1.08] | 0.029 [3.86] | 0.036 [8.11] | 1.01 | 1.05 | 1.18 | 0.010 | 0.030 | 0.134 |
| leapfrog_N160_d2p000_g1p000 | train | 0.022 [0.91] | 0.031 [3.29] | 0.054 [7.63] | 1.02 | 1.10 | 2.64 | 0.017 | 0.203 | 0.254 |
| leapfrog_N320_d0p750_g0p750 | train | 0.017 [1.04] | 0.024 [4.18] | 0.036 [8.82] | 1.01 | 1.05 | 1.17 | 0.007 | 0.052 | 0.192 |
| leapfrog_N320_d1p000_g0p500 | train | 0.014 [0.81] | 0.022 [2.77] | 0.039 [7.07] | 1.01 | 1.04 | 1.35 | 0.012 | 0.023 | 0.145 |
| leapfrog_N320_d1p000_g1p000 | train | 0.020 [1.35] | 0.029 [4.60] | 0.058 [9.41] | 1.02 | 1.11 | 1.35 | 0.013 | 0.143 | 0.386 |
| leapfrog_N320_d1p250_g0p750 | train | 0.019 [0.82] | 0.025 [3.26] | 0.035 [7.75] | 1.01 | 1.05 | 1.31 | 0.010 | 0.039 | 0.181 |
| leapfrog_N160_d0p750_g0p750 | val | 0.017 [1.04] | 0.022 [4.18] | 0.036 [8.80] | 1.01 | 1.06 | 1.18 | 0.008 | 0.058 | 0.189 |
| leapfrog_N160_d2p000_g0p500 | val | 0.011 [0.77] | 0.018 [2.37] | 0.027 [4.81] | 1.01 | 1.03 | 1.12 | 0.018 | 0.054 | 0.265 |
| leapfrog_N320_d0p750_g1p000 | val | 0.017 [1.33] | 0.025 [4.91] | 0.066 [10.22] | 1.02 | 1.09 | 1.29 | 0.009 | 0.049 | 0.480 |
| leapfrog_N640_d0p750_g1p000 | val | 0.017 [1.33] | 0.024 [4.91] | 0.059 [10.21] | 1.02 | 1.09 | 1.29 | 0.013 | 0.087 | 0.344 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.022 [0.71] | 0.026 [3.91] | 0.127 [8.68] | 1.02 | 1.13 | 1.50 | 0.009 | 0.092 | 0.550 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.024 [0.93] | 0.024 [4.00] | 0.052 [8.78] | 1.02 | 1.10 | 1.33 | 0.007 | 0.066 | 0.330 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.021 [1.09] | 0.022 [3.39] | 0.040 [6.88] | 1.02 | 1.08 | 1.29 | 0.007 | 0.102 | 0.160 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.011 [0.72] | 0.013 [1.62] | 0.020 [3.34] | 1.01 | 1.03 | 1.11 | 0.013 | 0.046 | 0.147 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.001 [0.53] | 0.018 [1.89] | 0.028 [3.94] | 1.00 | 1.00 | 1.00 | 0.001 | 0.008 | 0.027 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.019 [1.35] | 0.029 [4.59] | 0.055 [9.40] | 1.02 | 1.10 | 1.35 | 0.012 | 0.079 | 0.362 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.003 [0.23] | 0.021 [0.78] | 0.020 [1.64] | 1.00 | 1.01 | 1.03 | 0.002 | 0.004 | 0.016 |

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
