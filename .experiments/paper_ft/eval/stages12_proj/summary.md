# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/vortex_gino_full/best_model.pt` (epoch 80), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 0.05691 | 0.04674 | 0.3434 |
| TF grid vorticity relL2 | 0.08947 | 0.04439 | 0.6382 |
| TF velocity error share: vortex region | 0.04406 | 0.03625 | 0.2885 |
| TF velocity error share: far field | 0.03476 | 0.02919 | 0.1749 |
| TF particle velocity relL2 | 0.02713 | 0.02311 | 0.2083 |
| TF particle velocity-gradient relL2 | 0.03911 | 0.02694 | 0.2011 |
| TF particle circulation-rate relL2 | 0.05917 | 0.06256 | 0.5769 |
| rollout steps completed | 180 | 180 | 180 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0313 | 0.0748 | 0.154 | 0.192 | 0.374 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0851 | 0.149 | 0.298 | 0.419 | 0.701 |
| ring centroid \|Δz\|  [length] | 0.0275 | 0.0561 | 0.157 | 0.194 | 0.409 |
| ring radius \|ΔR\|  [length] | 0.00899 | 0.0175 | 0.111 | 0.172 | 0.186 |
| core-thickness ratio pred/true | 1.07 | 1.52 | 3.16 | 4.15 | 11.7 |
| core thickness, prediction  [length] | 0.072 | 0.103 | 0.208 | 0.262 | 0.633 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0116 | 0.0474 | 0.124 | 0.137 | 0.24 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0125 | 0.0762 | 0.144 | 0.237 | 0.367 |
| rollout grid velocity relL2 | 0.189 | 0.441 | 0.572 | 0.776 | 0.906 |
| rollout grid vorticity relL2 | 0.388 | 2.48 | 5.46 | 4.94 | 10.8 |
| centred linear-impulse drift vs truth | 0.0106 | 0.0244 | 0.0871 | 0.178 | 0.362 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 5.17e-09 | 8.91e-09 | 1e-08 | 1.6e-08 | 1.89e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0284 | 0.0376 | 0.0582 | 0.125 | 0.486 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.105 | 0.109 | 0.134 | 0.226 | 0.767 |
| ring centroid \|Δz\|  [length] | 0.0156 | 0.0266 | 0.0504 | 0.144 | 0.56 |
| ring radius \|ΔR\|  [length] | 0.00892 | 0.00371 | 0.014 | 0.0379 | 0.102 |
| core-thickness ratio pred/true | 1.11 | 1.29 | 1.73 | 2.17 | 7.55 |
| core thickness, prediction  [length] | 0.0771 | 0.0888 | 0.106 | 0.133 | 0.391 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.00794 | 0.0177 | 0.0398 | 0.068 | 0.249 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.00926 | 0.0212 | 0.0566 | 0.15 | 0.248 |
| rollout grid velocity relL2 | 0.0953 | 0.173 | 0.356 | 0.704 | 0.821 |
| rollout grid vorticity relL2 | 0.254 | 0.378 | 0.382 | 0.901 | 1.06 |
| centred linear-impulse drift vs truth | 0.00556 | 0.016 | 0.0327 | 0.061 | 0.222 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 6.11e-09 | 5.84e-09 | 7.75e-09 | 7.73e-09 | 8.74e-09 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.242 | 0.514 | 0.773 | 0.999 | 1.53 |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.349 | 0.674 | 0.984 | 1.27 | 1.95 |
| ring centroid \|Δz\|  [length] | 0.292 | 0.543 | 0.812 | 1.11 | 1.84 |
| ring radius \|ΔR\|  [length] | 0.0261 | 0.0631 | 0.0888 | 0.105 | 0.174 |
| core-thickness ratio pred/true | 2.15 | 3.65 | 4.95 | 6.14 | 9.01 |
| core thickness, prediction  [length] | 0.191 | 0.319 | 0.432 | 0.541 | 0.787 |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.109 | 0.193 | 0.266 | 0.33 | 0.484 |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.151 | 0.324 | 0.463 | 0.497 | 0.538 |
| rollout grid velocity relL2 | 0.706 | 0.822 | 0.883 | 0.831 | 0.916 |
| rollout grid vorticity relL2 | 4.53 | 1.9 | 1.83 | 1.87 | 8.53 |
| centred linear-impulse drift vs truth | 0.255 | 0.359 | 0.393 | 0.413 | 0.415 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 3.77e-09 | 7.92e-09 | 8.65e-09 | 1.33e-08 | 2.87e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.025 [1.04] | 0.116 [4.18] | 0.294 [8.80] | 1.03 | 3.09 | 9.39 | 0.101 | 0.488 | 0.750 |
| leapfrog_N160_d2p000_g0p500 | val | 0.048 [0.77] | 0.131 [2.37] | 0.411 [4.81] | 1.13 | 1.62 | 2.72 | 0.429 | 0.511 | 1.084 |
| leapfrog_N320_d0p750_g1p000 | val | 0.027 [1.33] | 0.189 [4.91] | 0.434 [10.22] | 1.06 | 3.99 | 17.08 | 0.112 | 0.597 | 0.975 |
| leapfrog_N640_d0p750_g1p000 | val | 0.025 [1.33] | 0.180 [4.91] | 0.357 [10.21] | 1.06 | 3.95 | 17.46 | 0.115 | 0.692 | 0.814 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.030 [0.71] | 0.069 [3.91] | 0.624 [8.68] | 1.10 | 1.78 | 5.64 | 0.100 | 0.377 | 0.828 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.027 [0.93] | 0.047 [4.00] | 0.348 [8.78] | 1.13 | 1.67 | 9.45 | 0.091 | 0.335 | 0.813 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.686 [1.09] | 2.205 [3.39] | 4.628 [6.88] | 4.27 | 10.82 | 18.17 | 1.069 | 1.065 | 1.089 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.053 [0.72] | 0.168 [1.62] | 0.231 [3.34] | 1.27 | 2.10 | 3.65 | 0.419 | 0.916 | 0.578 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.160 [0.53] | 0.613 [1.89] | 1.136 [3.94] | 2.01 | 5.53 | 13.15 | 0.826 | 1.024 | 1.110 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.029 [1.35] | 0.080 [4.59] | 0.313 [9.40] | 1.04 | 1.58 | 12.71 | 0.117 | 0.419 | 0.841 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.070 [0.23] | 0.107 [0.78] | 0.142 [1.64] | 1.05 | 1.34 | 1.06 | 0.511 | 0.527 | 0.887 |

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
