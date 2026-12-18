# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/ablation_seed2/best_model.pt` (epoch 76), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (0) training cases | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|---|
| TF grid velocity relL2 | 0.04333 | 0.0583 | 0.04675 | 0.3522 |
| TF grid vorticity relL2 | 0.05876 | 0.08731 | 0.04455 | 0.6579 |
| TF velocity error share: vortex region | 0.03474 | 0.04515 | 0.03531 | 0.2934 |
| TF velocity error share: far field | 0.02558 | 0.03576 | 0.03038 | 0.1834 |
| TF particle velocity relL2 | 0.02241 | 0.02793 | 0.02331 | 0.2102 |
| TF particle velocity-gradient relL2 | 0.03226 | 0.03799 | 0.02617 | 0.1974 |
| TF particle circulation-rate relL2 | 0.06428 | 0.06134 | 0.06495 | 0.5917 |
| rollout steps completed | 180 | 180 | 180 | 180 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (0) training cases  (8 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0278 | 0.0503 | 0.111 | 0.232 | 0.555 |
| persistence baseline: set distance / R0 | 0.984 | 2.18 | 3.64 | 5.06 | 7.97 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0917 | 0.122 | 0.22 | 0.441 | 1 |
| ring centroid \|Δz\|  [length] | 0.0191 | 0.0422 | 0.0899 | 0.25 | 0.545 |
| ring radius \|ΔR\|  [length] | 0.00963 | 0.0233 | 0.063 | 0.112 | 0.209 |
| core-thickness ratio pred/true | 1.06 | 1.25 | 2.12 | 4.19 | 20.6 |
| core thickness, prediction  [length] | 0.0725 | 0.0843 | 0.14 | 0.263 | 0.692 |
| core thickness, truth  [length] | 0.0682 | 0.0683 | 0.068 | 0.065 | 0.0505 |
| ring asymmetry, prediction  [length] | 0.00644 | 0.0247 | 0.0779 | 0.165 | 0.44 |
| ring asymmetry, truth  [length] | 3.05e-05 | 4.28e-05 | 0.000102 | 0.000245 | 0.000455 |
| ring axis offset, prediction  [length] | 0.00832 | 0.0452 | 0.108 | 0.251 | 0.581 |
| rollout grid velocity relL2 | 0.115 | 0.224 | 0.473 | 0.721 | 0.998 |
| rollout grid vorticity relL2 | 0.348 | 0.854 | 1.79 | 4.92 | 2.93 |
| centred linear-impulse drift vs truth | 0.00438 | 0.0172 | 0.0691 | 0.175 | 0.425 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00179 | 0.00989 | 0.0248 | 0.0567 | 0.102 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0351 | 0.113 | 0.193 | 0.36 | 0.809 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0993 | 0.201 | 0.385 | 0.647 | 1.35 |
| ring centroid \|Δz\|  [length] | 0.0228 | 0.0904 | 0.222 | 0.272 | 0.602 |
| ring radius \|ΔR\|  [length] | 0.0195 | 0.076 | 0.104 | 0.173 | 0.51 |
| core-thickness ratio pred/true | 1.14 | 2.09 | 3.92 | 7.4 | 23.1 |
| core thickness, prediction  [length] | 0.0767 | 0.139 | 0.254 | 0.459 | 1.26 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0156 | 0.0765 | 0.167 | 0.306 | 0.865 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0184 | 0.0861 | 0.202 | 0.392 | 0.643 |
| rollout grid velocity relL2 | 0.229 | 0.567 | 0.692 | 0.946 | 0.965 |
| rollout grid vorticity relL2 | 0.465 | 1.72 | 6.22 | 3.92 | 11.9 |
| centred linear-impulse drift vs truth | 0.0164 | 0.0504 | 0.158 | 0.343 | 0.56 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00386 | 0.0157 | 0.0559 | 0.11 | 0.144 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0294 | 0.0564 | 0.142 | 0.263 | 0.648 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.105 | 0.128 | 0.234 | 0.451 | 1.19 |
| ring centroid \|Δz\|  [length] | 0.0148 | 0.0449 | 0.0427 | 0.147 | 0.567 |
| ring radius \|ΔR\|  [length] | 0.0116 | 0.0182 | 0.0492 | 0.0647 | 0.227 |
| core-thickness ratio pred/true | 1.13 | 1.45 | 1.96 | 3.08 | 13.1 |
| core thickness, prediction  [length] | 0.0777 | 0.0983 | 0.121 | 0.182 | 0.672 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.0104 | 0.0341 | 0.0628 | 0.114 | 0.479 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.0114 | 0.077 | 0.267 | 0.476 | 0.944 |
| rollout grid velocity relL2 | 0.11 | 0.338 | 0.66 | 0.86 | 1.07 |
| rollout grid vorticity relL2 | 0.264 | 0.574 | 0.897 | 1.16 | 1.21 |
| centred linear-impulse drift vs truth | 0.0143 | 0.0348 | 0.102 | 0.167 | 0.372 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00369 | 0.011 | 0.0353 | 0.0508 | 0.15 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.25 | 0.541 | 0.794 | 1.03 | 1.6 |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.362 | 0.719 | 1.06 | 1.42 | 2.24 |
| ring centroid \|Δz\|  [length] | 0.318 | 0.599 | 0.858 | 1.12 | 1.86 |
| ring radius \|ΔR\|  [length] | 0.0591 | 0.0854 | 0.0564 | 0.128 | 0.414 |
| core-thickness ratio pred/true | 1.84 | 3.52 | 5.53 | 8.25 | 13.9 |
| core thickness, prediction  [length] | 0.165 | 0.323 | 0.509 | 0.744 | 1.2 |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0884 | 0.208 | 0.353 | 0.518 | 0.813 |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.11 | 0.261 | 0.377 | 0.435 | 0.528 |
| rollout grid velocity relL2 | 0.697 | 0.847 | 0.907 | 0.895 | 1.04 |
| rollout grid vorticity relL2 | 4.92 | 2.22 | 2.54 | 1.59 | 8.99 |
| centred linear-impulse drift vs truth | 0.205 | 0.301 | 0.312 | 0.356 | 0.474 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.0786 | 0.0923 | 0.12 | 0.0938 | 0.0981 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| isolated_N320_g20p000_sigma0p080 | train | 0.022 [1.13] | 0.080 [3.51] | 0.770 [7.23] | 1.01 | 2.90 | 59.30 | 0.057 | 0.423 | 1.016 |
| leapfrog_N160_d0p750_g0p500 | train | 0.028 [0.74] | 0.135 [3.62] | 0.452 [7.72] | 1.04 | 2.23 | 11.29 | 0.088 | 0.634 | 0.947 |
| leapfrog_N160_d1p000_g0p750 | train | 0.030 [1.08] | 0.133 [3.86] | 0.413 [8.11] | 1.05 | 1.56 | 9.31 | 0.154 | 0.583 | 0.940 |
| leapfrog_N160_d2p000_g1p000 | train | 0.027 [0.91] | 0.070 [3.29] | 0.559 [7.63] | 1.09 | 1.52 | 28.51 | 0.114 | 0.352 | 0.937 |
| leapfrog_N320_d0p750_g0p750 | train | 0.029 [1.04] | 0.162 [4.18] | 0.609 [8.82] | 1.06 | 3.91 | 17.18 | 0.124 | 0.575 | 1.005 |
| leapfrog_N320_d1p000_g0p500 | train | 0.030 [0.81] | 0.096 [2.77] | 0.532 [7.07] | 1.05 | 1.57 | 8.77 | 0.137 | 0.277 | 1.059 |
| leapfrog_N320_d1p000_g1p000 | train | 0.031 [1.35] | 0.152 [4.60] | 0.559 [9.41] | 1.12 | 2.06 | 21.56 | 0.093 | 0.692 | 1.040 |
| leapfrog_N320_d1p250_g0p750 | train | 0.025 [0.82] | 0.060 [3.26] | 0.543 [7.75] | 1.06 | 1.18 | 9.04 | 0.154 | 0.245 | 1.040 |
| leapfrog_N160_d0p750_g0p750 | val | 0.029 [1.04] | 0.166 [4.18] | 0.533 [8.80] | 1.05 | 3.92 | 15.08 | 0.128 | 0.567 | 0.938 |
| leapfrog_N160_d2p000_g0p500 | val | 0.050 [0.77] | 0.231 [2.37] | 0.558 [4.81] | 1.12 | 1.71 | 4.51 | 0.487 | 0.671 | 0.953 |
| leapfrog_N320_d0p750_g1p000 | val | 0.032 [1.33] | 0.187 [4.91] | 1.082 [10.22] | 1.20 | 5.05 | 35.69 | 0.138 | 0.749 | 1.027 |
| leapfrog_N640_d0p750_g1p000 | val | 0.030 [1.33] | 0.188 [4.91] | 1.065 [10.21] | 1.20 | 5.01 | 36.96 | 0.162 | 0.782 | 0.944 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.030 [0.71] | 0.101 [3.91] | 0.840 [8.68] | 1.12 | 1.91 | 14.93 | 0.116 | 0.505 | 1.120 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.029 [0.93] | 0.183 [4.00] | 0.456 [8.78] | 1.13 | 2.02 | 11.28 | 0.105 | 0.815 | 1.013 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.717 [1.09] | 2.274 [3.39] | 4.567 [6.88] | 3.23 | 10.67 | 23.44 | 0.999 | 1.063 | 1.066 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.060 [0.72] | 0.193 [1.62] | 0.513 [3.34] | 1.34 | 2.59 | 11.82 | 0.445 | 0.948 | 1.061 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.153 [0.53] | 0.602 [1.89] | 1.175 [3.94] | 1.74 | 7.50 | 19.05 | 0.835 | 1.083 | 1.148 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.031 [1.35] | 0.152 [4.59] | 0.528 [9.40] | 1.12 | 2.06 | 22.91 | 0.119 | 0.607 | 0.945 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.069 [0.23] | 0.108 [0.78] | 0.127 [1.64] | 1.05 | 1.38 | 1.17 | 0.508 | 0.537 | 0.871 |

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
