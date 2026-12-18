# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/vortex_gino_full/best_model.pt` (epoch 80), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (0) training cases | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|---|
| TF grid velocity relL2 | 0.04352 | 0.05691 | 0.04674 | 0.3434 |
| TF grid vorticity relL2 | 0.05834 | 0.08947 | 0.04439 | 0.6382 |
| TF velocity error share: vortex region | 0.03545 | 0.04406 | 0.03625 | 0.2885 |
| TF velocity error share: far field | 0.02492 | 0.03476 | 0.02919 | 0.1749 |
| TF particle velocity relL2 | 0.02286 | 0.02713 | 0.02311 | 0.2083 |
| TF particle velocity-gradient relL2 | 0.0331 | 0.03911 | 0.02694 | 0.2011 |
| TF particle circulation-rate relL2 | 0.06295 | 0.05917 | 0.06256 | 0.5769 |
| rollout steps completed | 180 | 180 | 180 | 180 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (0) training cases  (8 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0258 | 0.0355 | 0.0663 | 0.148 | 0.416 |
| persistence baseline: set distance / R0 | 0.984 | 2.18 | 3.64 | 5.06 | 7.97 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0863 | 0.102 | 0.147 | 0.274 | 0.703 |
| ring centroid \|Δz\|  [length] | 0.0161 | 0.0209 | 0.0561 | 0.149 | 0.298 |
| ring radius \|ΔR\|  [length] | 0.00662 | 0.00959 | 0.0236 | 0.0744 | 0.214 |
| core-thickness ratio pred/true | 1.05 | 1.14 | 1.62 | 2.88 | 16.7 |
| core thickness, prediction  [length] | 0.0718 | 0.0773 | 0.107 | 0.181 | 0.477 |
| core thickness, truth  [length] | 0.0682 | 0.0683 | 0.068 | 0.065 | 0.0505 |
| ring asymmetry, prediction  [length] | 0.00629 | 0.0172 | 0.0481 | 0.108 | 0.281 |
| ring asymmetry, truth  [length] | 3.05e-05 | 4.28e-05 | 0.000102 | 0.000245 | 0.000455 |
| ring axis offset, prediction  [length] | 0.00529 | 0.0277 | 0.0779 | 0.173 | 0.534 |
| rollout grid velocity relL2 | 0.0998 | 0.143 | 0.357 | 0.629 | 0.946 |
| rollout grid vorticity relL2 | 0.314 | 0.518 | 1.39 | 7.09 | 3.54 |
| centred linear-impulse drift vs truth | 0.00527 | 0.0104 | 0.0326 | 0.0906 | 0.318 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00164 | 0.00648 | 0.021 | 0.0464 | 0.123 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0313 | 0.0734 | 0.161 | 0.298 | 0.806 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0852 | 0.147 | 0.3 | 0.554 | 1.33 |
| ring centroid \|Δz\|  [length] | 0.0273 | 0.0561 | 0.149 | 0.241 | 0.373 |
| ring radius \|ΔR\|  [length] | 0.00896 | 0.0174 | 0.0891 | 0.209 | 0.569 |
| core-thickness ratio pred/true | 1.07 | 1.5 | 3.27 | 6.24 | 23.7 |
| core thickness, prediction  [length] | 0.0721 | 0.101 | 0.216 | 0.395 | 1.29 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.012 | 0.0468 | 0.129 | 0.271 | 0.995 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0128 | 0.0701 | 0.175 | 0.393 | 0.746 |
| rollout grid velocity relL2 | 0.189 | 0.438 | 0.584 | 0.92 | 0.985 |
| rollout grid vorticity relL2 | 0.387 | 2.44 | 9.57 | 5.42 | 33.2 |
| centred linear-impulse drift vs truth | 0.0112 | 0.0215 | 0.101 | 0.253 | 0.682 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00251 | 0.00431 | 0.049 | 0.127 | 0.151 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0284 | 0.0412 | 0.0992 | 0.236 | 0.631 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.105 | 0.113 | 0.186 | 0.38 | 1.14 |
| ring centroid \|Δz\|  [length] | 0.0157 | 0.0284 | 0.0566 | 0.122 | 0.459 |
| ring radius \|ΔR\|  [length] | 0.00894 | 0.00611 | 0.0152 | 0.0712 | 0.218 |
| core-thickness ratio pred/true | 1.12 | 1.33 | 2.07 | 3.12 | 14 |
| core thickness, prediction  [length] | 0.0772 | 0.0915 | 0.127 | 0.186 | 0.709 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.00832 | 0.0228 | 0.0624 | 0.117 | 0.461 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.0102 | 0.0505 | 0.185 | 0.453 | 0.915 |
| rollout grid velocity relL2 | 0.0955 | 0.213 | 0.541 | 0.855 | 1.05 |
| rollout grid vorticity relL2 | 0.257 | 0.447 | 0.757 | 1.4 | 1.11 |
| centred linear-impulse drift vs truth | 0.0057 | 0.0247 | 0.0641 | 0.145 | 0.448 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00371 | 0.0166 | 0.0366 | 0.0805 | 0.141 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.244 | 0.542 | 0.855 | 1.13 | 1.72 |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.352 | 0.707 | 1.09 | 1.46 | 2.27 |
| ring centroid \|Δz\|  [length] | 0.306 | 0.566 | 0.816 | 1.1 | 1.92 |
| ring radius \|ΔR\|  [length] | 0.0368 | 0.0871 | 0.0622 | 0.152 | 0.292 |
| core-thickness ratio pred/true | 1.95 | 3.75 | 5.76 | 7.77 | 11.3 |
| core thickness, prediction  [length] | 0.175 | 0.345 | 0.553 | 0.759 | 1.05 |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0966 | 0.209 | 0.346 | 0.468 | 0.66 |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.0993 | 0.277 | 0.379 | 0.395 | 0.483 |
| rollout grid velocity relL2 | 0.708 | 0.817 | 0.899 | 0.871 | 1.01 |
| rollout grid vorticity relL2 | 4.06 | 1.85 | 1.75 | 1.65 | 9.67 |
| centred linear-impulse drift vs truth | 0.193 | 0.272 | 0.365 | 0.423 | 0.534 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.0544 | 0.0829 | 0.0463 | 0.0495 | 0.0581 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| isolated_N320_g20p000_sigma0p080 | train | 0.022 [1.13] | 0.049 [3.51] | 0.674 [7.23] | 1.03 | 1.66 | 68.88 | 0.047 | 0.282 | 0.958 |
| leapfrog_N160_d0p750_g0p500 | train | 0.025 [0.74] | 0.064 [3.62] | 0.297 [7.72] | 1.04 | 1.37 | 6.42 | 0.078 | 0.356 | 0.871 |
| leapfrog_N160_d1p000_g0p750 | train | 0.027 [1.08] | 0.077 [3.86] | 0.334 [8.11] | 1.06 | 1.47 | 5.98 | 0.124 | 0.429 | 0.920 |
| leapfrog_N160_d2p000_g1p000 | train | 0.025 [0.91] | 0.043 [3.29] | 0.429 [7.63] | 1.05 | 1.15 | 12.26 | 0.081 | 0.235 | 0.967 |
| leapfrog_N320_d0p750_g0p750 | train | 0.024 [1.04] | 0.109 [4.18] | 0.279 [8.82] | 1.04 | 3.02 | 9.04 | 0.095 | 0.490 | 0.839 |
| leapfrog_N320_d1p000_g0p500 | train | 0.028 [0.81] | 0.053 [2.77] | 0.460 [7.07] | 1.07 | 1.37 | 6.23 | 0.131 | 0.237 | 1.072 |
| leapfrog_N320_d1p000_g1p000 | train | 0.028 [1.35] | 0.096 [4.60] | 0.505 [9.41] | 1.04 | 1.67 | 19.80 | 0.091 | 0.660 | 1.056 |
| leapfrog_N320_d1p250_g0p750 | train | 0.026 [0.82] | 0.039 [3.26] | 0.353 [7.75] | 1.09 | 1.24 | 4.68 | 0.150 | 0.168 | 0.887 |
| leapfrog_N160_d0p750_g0p750 | val | 0.025 [1.04] | 0.114 [4.18] | 0.420 [8.80] | 1.03 | 3.10 | 10.70 | 0.101 | 0.485 | 0.939 |
| leapfrog_N160_d2p000_g0p500 | val | 0.048 [0.77] | 0.133 [2.37] | 0.572 [4.81] | 1.14 | 1.65 | 6.65 | 0.431 | 0.511 | 1.052 |
| leapfrog_N320_d0p750_g1p000 | val | 0.027 [1.33] | 0.206 [4.91] | 1.204 [10.22] | 1.06 | 4.18 | 41.65 | 0.110 | 0.628 | 0.987 |
| leapfrog_N640_d0p750_g1p000 | val | 0.025 [1.33] | 0.193 [4.91] | 1.028 [10.21] | 1.06 | 4.14 | 35.85 | 0.114 | 0.714 | 0.961 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.030 [0.71] | 0.117 [3.91] | 0.756 [8.68] | 1.11 | 2.16 | 12.44 | 0.100 | 0.562 | 1.010 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.027 [0.93] | 0.082 [4.00] | 0.506 [8.78] | 1.13 | 1.99 | 15.55 | 0.091 | 0.521 | 1.084 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.696 [1.09] | 2.392 [3.39] | 4.917 [6.88] | 3.57 | 10.67 | 19.67 | 1.075 | 1.063 | 1.079 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.053 [0.72] | 0.177 [1.62] | 0.448 [3.34] | 1.28 | 2.10 | 5.52 | 0.421 | 0.923 | 1.114 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.156 [0.53] | 0.744 [1.89] | 1.394 [3.94] | 1.88 | 8.94 | 19.03 | 0.825 | 1.085 | 0.979 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.029 [1.35] | 0.095 [4.59] | 0.510 [9.40] | 1.04 | 1.65 | 19.90 | 0.115 | 0.503 | 0.978 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.070 [0.23] | 0.107 [0.78] | 0.141 [1.64] | 1.05 | 1.35 | 1.05 | 0.511 | 0.526 | 0.887 |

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
