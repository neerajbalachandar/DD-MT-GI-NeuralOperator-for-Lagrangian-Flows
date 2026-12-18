# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/vortex_gino_finetune/best_model.pt` (epoch 13), integrator rk4 with 8 substeps per saved interval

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
| set distance / R0 | 0.0178 | 0.0194 | 0.0257 | 0.0297 | 0.0516 |
| persistence baseline: set distance / R0 | 0.984 | 2.18 | 3.64 | 5.06 | 7.97 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0295 | 0.081 | 0.0847 | 0.0925 | 0.112 |
| ring centroid \|Δz\|  [length] | 0.00138 | 0.0051 | 0.015 | 0.0268 | 0.0692 |
| ring radius \|ΔR\|  [length] | 0.000225 | 0.000801 | 0.00339 | 0.00542 | 0.0141 |
| core-thickness ratio pred/true | 1.02 | 1.04 | 1.07 | 1.12 | 2.37 |
| core thickness, prediction  [length] | 0.0694 | 0.0708 | 0.0726 | 0.0724 | 0.0711 |
| core thickness, truth  [length] | 0.0682 | 0.0683 | 0.068 | 0.065 | 0.0505 |
| ring asymmetry, prediction  [length] | 5.69e-07 | 7.06e-07 | 1.83e-05 | 0.000302 | 0.000806 |
| ring asymmetry, truth  [length] | 3.05e-05 | 4.28e-05 | 0.000102 | 0.000245 | 0.000455 |
| ring axis offset, prediction  [length] | 7.55e-07 | 1.14e-06 | 1.39e-05 | 0.000249 | 0.00116 |
| rollout grid velocity relL2 | 0.011 | 0.0339 | 0.0767 | 0.113 | 0.266 |
| rollout grid vorticity relL2 | 0.106 | 0.243 | 0.241 | 0.605 | 1.21 |
| centred linear-impulse drift vs truth | 0.000121 | 0.000337 | 0.000421 | 0.00052 | 0.00104 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 5.34e-08 | 5.63e-08 | 7.16e-08 | 7.35e-08 | 7.44e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0157 | 0.0202 | 0.0233 | 0.0281 | 0.0468 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0293 | 0.0947 | 0.0739 | 0.0854 | 0.11 |
| ring centroid \|Δz\|  [length] | 0.00114 | 0.00564 | 0.0124 | 0.0254 | 0.0646 |
| ring radius \|ΔR\|  [length] | 0.000146 | 0.0022 | 0.0043 | 0.00669 | 0.0144 |
| core-thickness ratio pred/true | 1.02 | 1.04 | 1.06 | 1.1 | 1.22 |
| core thickness, prediction  [length] | 0.0683 | 0.0705 | 0.0695 | 0.0703 | 0.0693 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 4.76e-07 | 6.51e-07 | 9.01e-06 | 0.000152 | 0.000602 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 4.93e-07 | 2.81e-07 | 4.15e-06 | 0.000109 | 0.000638 |
| rollout grid velocity relL2 | 0.012 | 0.03 | 0.0616 | 0.102 | 0.314 |
| rollout grid vorticity relL2 | 0.0641 | 0.153 | 0.273 | 0.34 | 14.2 |
| centred linear-impulse drift vs truth | 0.000143 | 0.00026 | 0.000279 | 0.000265 | 0.000433 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 5.61e-08 | 6.27e-08 | 6.85e-08 | 7.28e-08 | 6.91e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0229 | 0.0232 | 0.0243 | 0.0379 | 0.0922 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0403 | 0.106 | 0.0863 | 0.102 | 0.154 |
| ring centroid \|Δz\|  [length] | 0.00189 | 0.00975 | 0.0146 | 0.045 | 0.12 |
| ring radius \|ΔR\|  [length] | 0.000241 | 0.00161 | 0.00378 | 0.00671 | 0.0395 |
| core-thickness ratio pred/true | 1.02 | 1.06 | 1.12 | 1.17 | 1.41 |
| core thickness, prediction  [length] | 0.0705 | 0.0733 | 0.0693 | 0.0712 | 0.0708 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 3.46e-07 | 4.34e-07 | 6.8e-06 | 0.000233 | 0.000482 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 2.73e-07 | 7.88e-07 | 6.86e-06 | 0.000218 | 0.00081 |
| rollout grid velocity relL2 | 0.00809 | 0.0675 | 0.087 | 0.176 | 0.436 |
| rollout grid vorticity relL2 | 0.058 | 0.18 | 0.131 | 0.217 | 0.545 |
| centred linear-impulse drift vs truth | 5.82e-05 | 0.00015 | 0.000194 | 0.000375 | 0.000545 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 4.77e-08 | 5.37e-08 | 6.88e-08 | 6.92e-08 | 7.05e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.00896 | 0.0118 | 0.0187 | 0.0213 | 0.0267 |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0154 | 0.0498 | 0.0362 | 0.0696 | 0.0944 |
| ring centroid \|Δz\|  [length] | 0.000564 | 0.00239 | 0.00541 | 0.00959 | 0.0246 |
| ring radius \|ΔR\|  [length] | 3.92e-05 | 0.000276 | 0.000943 | 0.000302 | 0.000759 |
| core-thickness ratio pred/true | 1.01 | 1.02 | 1.03 | 1.05 | 1.11 |
| core thickness, prediction  [length] | 0.0951 | 0.0946 | 0.0921 | 0.0905 | 0.0905 |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0133 | 0.0132 | 0.0108 | 0.00845 | 0.00858 |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.000752 | 0.00158 | 0.00199 | 0.00217 | 0.00242 |
| rollout grid velocity relL2 | 0.00558 | 0.0118 | 0.0408 | 0.0413 | 0.0874 |
| rollout grid vorticity relL2 | 0.0551 | 0.0731 | 0.118 | 0.146 | 0.418 |
| centred linear-impulse drift vs truth | 3.84e-05 | 7.84e-05 | 0.000136 | 0.000325 | 0.000498 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 7.88e-08 | 1.42e-07 | 7.42e-08 | 8.4e-08 | 8.38e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| isolated_N320_g20p000_sigma0p080 | train | 0.018 [1.13] | 0.024 [3.51] | 0.118 [7.23] | 1.03 | 1.12 | 8.68 | 0.014 | 0.072 | 0.519 |
| leapfrog_N160_d0p750_g0p500 | train | 0.013 [0.74] | 0.023 [3.62] | 0.040 [7.72] | 1.01 | 1.06 | 1.22 | 0.003 | 0.038 | 0.348 |
| leapfrog_N160_d1p000_g0p750 | train | 0.019 [1.08] | 0.029 [3.86] | 0.037 [8.11] | 1.01 | 1.05 | 1.18 | 0.010 | 0.031 | 0.134 |
| leapfrog_N160_d2p000_g1p000 | train | 0.022 [0.91] | 0.031 [3.29] | 0.052 [7.63] | 1.02 | 1.10 | 2.65 | 0.017 | 0.207 | 0.237 |
| leapfrog_N320_d0p750_g0p750 | train | 0.017 [1.04] | 0.024 [4.18] | 0.035 [8.82] | 1.01 | 1.06 | 1.18 | 0.007 | 0.059 | 0.180 |
| leapfrog_N320_d1p000_g0p500 | train | 0.014 [0.81] | 0.022 [2.77] | 0.038 [7.07] | 1.01 | 1.05 | 1.34 | 0.012 | 0.024 | 0.145 |
| leapfrog_N320_d1p000_g1p000 | train | 0.020 [1.35] | 0.027 [4.60] | 0.058 [9.41] | 1.02 | 1.11 | 1.35 | 0.014 | 0.153 | 0.385 |
| leapfrog_N320_d1p250_g0p750 | train | 0.019 [0.82] | 0.026 [3.26] | 0.035 [7.75] | 1.01 | 1.05 | 1.32 | 0.010 | 0.030 | 0.180 |
| leapfrog_N160_d0p750_g0p750 | val | 0.017 [1.04] | 0.022 [4.18] | 0.036 [8.80] | 1.01 | 1.06 | 1.18 | 0.008 | 0.059 | 0.181 |
| leapfrog_N160_d2p000_g0p500 | val | 0.011 [0.77] | 0.019 [2.37] | 0.027 [4.81] | 1.01 | 1.03 | 1.13 | 0.018 | 0.056 | 0.265 |
| leapfrog_N320_d0p750_g1p000 | val | 0.017 [1.33] | 0.028 [4.91] | 0.065 [10.22] | 1.02 | 1.08 | 1.30 | 0.009 | 0.049 | 0.473 |
| leapfrog_N640_d0p750_g1p000 | val | 0.017 [1.33] | 0.025 [4.91] | 0.059 [10.21] | 1.02 | 1.08 | 1.29 | 0.013 | 0.083 | 0.339 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.022 [0.71] | 0.025 [3.91] | 0.132 [8.68] | 1.03 | 1.13 | 1.48 | 0.009 | 0.103 | 0.549 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.023 [0.93] | 0.024 [4.00] | 0.052 [8.78] | 1.02 | 1.10 | 1.34 | 0.007 | 0.071 | 0.324 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.021 [1.09] | 0.023 [3.39] | 0.040 [6.88] | 1.02 | 1.08 | 1.29 | 0.007 | 0.104 | 0.161 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.011 [0.72] | 0.013 [1.62] | 0.020 [3.34] | 1.01 | 1.03 | 1.11 | 0.013 | 0.047 | 0.147 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.001 [0.53] | 0.018 [1.89] | 0.027 [3.94] | 1.00 | 1.00 | 1.00 | 0.001 | 0.008 | 0.027 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.019 [1.35] | 0.027 [4.59] | 0.055 [9.40] | 1.02 | 1.10 | 1.35 | 0.012 | 0.079 | 0.361 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.003 [0.23] | 0.021 [0.78] | 0.020 [1.64] | 1.00 | 1.01 | 1.03 | 0.002 | 0.004 | 0.015 |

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
