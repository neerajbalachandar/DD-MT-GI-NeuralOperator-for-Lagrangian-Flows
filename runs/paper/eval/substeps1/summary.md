# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/runs/vortex_gino_full/best_model.pt` (epoch 80), integrator rk4 with 1 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 0.05691 | 0.04674 | 0.3434 |
| TF grid vorticity relL2 | 0.07703 | 0.04445 | 0.6063 |
| TF velocity error share: vortex region | 0.04172 | 0.03348 | 0.2481 |
| TF velocity error share: far field | 0.03747 | 0.03228 | 0.2316 |
| TF particle velocity relL2 | 0.02713 | 0.02312 | 0.2083 |
| TF particle velocity-gradient relL2 | 0.03911 | 0.02694 | 0.2011 |
| TF particle circulation-rate relL2 | 0.05917 | 0.06256 | 0.5769 |
| rollout steps completed | 179.5 | 180 | 180 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0426 | 0.105 | 0.192 | 0.362 | 0.963 (n=3/4) |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0905 | 0.153 | 0.255 | 0.566 | 1.41 (n=3/4) |
| ring centroid \|Δz\|  [length] | 0.0414 | 0.106 | 0.121 | 0.266 | 0.634 (n=3/4) |
| ring radius \|ΔR\|  [length] | 0.00858 | 0.035 | 0.0844 | 0.203 | 0.546 (n=3/4) |
| core-thickness ratio pred/true | 0.648 | 0.824 | 2.02 | 6.22 | 21.9 (n=3/4) |
| core thickness, prediction  [length] | 0.0438 | 0.0549 | 0.135 | 0.396 | 1.21 (n=3/4) |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0109 | 0.033 | 0.0953 | 0.284 | 0.953 (n=3/4) |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0113 | 0.0552 | 0.204 | 0.485 | 0.963 (n=3/4) |
| rollout grid velocity relL2 | 0.284 | 0.53 | 0.687 | 0.973 | 1.14 (n=3/4) |
| rollout grid vorticity relL2 | 0.927 | 0.91 | 6.02 | 2.48 | 1.33 (n=3/4) |
| centred linear-impulse drift vs truth | 0.021 | 0.0385 | 0.111 | 0.27 | 0.701 (n=3/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00188 | 0.0184 | 0.0571 | 0.163 | 0.171 (n=3/4) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.25 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0377 | 0.0903 | 0.141 | 0.342 | 0.643 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0778 | 0.144 | 0.202 | 0.47 | 1.35 |
| ring centroid \|Δz\|  [length] | 0.0176 | 0.0951 | 0.0848 | 0.254 | 0.645 |
| ring radius \|ΔR\|  [length] | 0.013 | 0.0312 | 0.0725 | 0.235 | 0.396 |
| core-thickness ratio pred/true | 0.51 | 0.907 | 2 | 5.56 | 19.8 |
| core thickness, prediction  [length] | 0.0365 | 0.0626 | 0.12 | 0.356 | 1.01 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.0107 | 0.0409 | 0.0875 | 0.283 | 0.721 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.00999 | 0.0814 | 0.193 | 0.4 | 0.762 |
| rollout grid velocity relL2 | 0.172 | 0.464 | 0.656 | 0.933 | 1.02 |
| rollout grid vorticity relL2 | 0.603 | 1.77 | 1.3 | 1.18 | 1.15 |
| centred linear-impulse drift vs truth | 0.0211 | 0.0452 | 0.125 | 0.257 | 0.572 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00313 | 0.0201 | 0.0539 | 0.113 | 0.157 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.241 | 0.548 | 0.867 | 1.16 | 1.78 |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.345 | 0.7 | 1.09 | 1.47 | 2.25 |
| ring centroid \|Δz\|  [length] | 0.302 | 0.58 | 0.846 | 1.11 | 1.89 |
| ring radius \|ΔR\|  [length] | 0.0378 | 0.0932 | 0.0634 | 0.154 | 0.353 |
| core-thickness ratio pred/true | 1.79 | 3.4 | 5.39 | 7.32 | 10.8 |
| core thickness, prediction  [length] | 0.163 | 0.31 | 0.515 | 0.729 | 1.03 |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0935 | 0.193 | 0.337 | 0.454 | 0.645 |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.104 | 0.277 | 0.392 | 0.438 | 0.482 |
| rollout grid velocity relL2 | 0.736 | 0.937 | 0.92 | 0.913 | 1.03 |
| rollout grid vorticity relL2 | 5.13 | 2.31 | 2.19 | 1.04 | 9.65 |
| centred linear-impulse drift vs truth | 0.192 | 0.321 | 0.391 | 0.465 | 0.524 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.0342 | 0.0854 | 0.0704 | 0.0494 | 0.0687 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.038 [1.04] | 0.161 [4.18] | 0.749 [8.80] | 0.58 | 2.23 | 18.40 | 0.151 | 0.632 | 1.080 |
| leapfrog_N160_d2p000_g0p500 | val | 0.059 [0.77] | 0.223 [2.37] | 0.711 [4.81] | 0.75 | 1.56 | 5.70 | 0.657 | 0.786 | 1.216 |
| leapfrog_N320_d0p750_g1p000 | val | 0.038 [1.33] | 0.197 [4.91] | 1.428 [10.22] | 0.63 | 2.15 | 41.58 | 0.148 | 0.607 | 1.117 |
| leapfrog_N640_d0p750_g1p000 | val | 0.036 [1.33] | 0.188 [4.91] | - [10.21] | 0.63 | 2.13 | - | 0.179 | 0.724 | - |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.040 [0.71] | 0.148 [3.91] | 0.572 [8.68] | 0.44 | 1.55 | 12.12 | 0.182 | 0.643 | 0.996 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.035 [0.93] | 0.134 [4.00] | 0.713 [8.78] | 0.58 | 2.44 | 27.55 | 0.161 | 0.668 | 1.045 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.680 [1.09] | 2.379 [3.39] | 5.028 [6.88] | 3.34 | 10.06 | 18.52 | 1.068 | 1.068 | 1.078 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.061 [0.72] | 0.269 [1.62] | 0.404 [3.34] | 0.96 | 1.86 | 3.76 | 0.540 | 0.968 | 1.171 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.154 [0.53] | 0.714 [1.89] | 1.533 [3.94] | 1.81 | 8.29 | 19.92 | 0.827 | 1.118 | 1.000 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.036 [1.35] | 0.219 [4.59] | 0.728 [9.40] | 0.57 | 2.00 | 22.81 | 0.252 | 0.758 | 0.966 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.070 [0.23] | 0.107 [0.78] | 0.139 [1.64] | 1.05 | 1.34 | 1.05 | 0.510 | 0.525 | 0.883 |

## Cases per group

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
