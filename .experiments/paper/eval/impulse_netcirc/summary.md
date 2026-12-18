# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/runs/vortex_gino_full/best_model.pt` (epoch 80), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 0.05691 | 0.04674 | 0.3434 |
| TF grid vorticity relL2 | 0.07703 | 0.04445 | 0.6063 |
| TF velocity error share: vortex region | 0.04172 | 0.03348 | 0.2481 |
| TF velocity error share: far field | 0.03747 | 0.03228 | 0.2316 |
| TF particle velocity relL2 | 0.02713 | 0.02311 | 0.2083 |
| TF particle velocity-gradient relL2 | 0.03911 | 0.02694 | 0.2011 |
| TF particle circulation-rate relL2 | 0.05917 | 0.06256 | 0.5769 |
| rollout steps completed | 170.8 | 180 | 156.8 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0335 | 0.0869 | 0.187 | 0.297 | 0.679 (n=2/4) |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0869 | 0.163 | 0.343 | 0.568 | 0.958 (n=2/4) |
| ring centroid \|Δz\|  [length] | 0.0351 | 0.0678 | 0.19 | 0.43 | 0.761 (n=2/4) |
| ring radius \|ΔR\|  [length] | 0.0104 | 0.0233 | 0.13 | 0.17 | 0.112 (n=2/4) |
| core-thickness ratio pred/true | 1.07 | 1.54 | 3.36 | 4.38 | 7.57 (n=2/4) |
| core thickness, prediction  [length] | 0.0721 | 0.104 | 0.219 | 0.274 | 0.447 (n=2/4) |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.012 | 0.048 | 0.134 | 0.125 | 0.247 (n=2/4) |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0141 | 0.0716 | 0.179 | 0.172 | 0.23 (n=2/4) |
| rollout grid velocity relL2 | 0.225 | 0.486 | 0.704 | 1.02 | 1.21 (n=2/4) |
| rollout grid vorticity relL2 | 0.428 | 1.32 | 7.67 | 3.67 | 1.42 (n=2/4) |
| centred linear-impulse drift vs truth | 0.000142 | 0.000259 | 0.000279 | 0.000205 | 0.000184 (n=2/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 6.08e-09 | 1.48e-08 | 3.9e-08 | 6.3e-08 | 3.5e-08 (n=2/4) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.50 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0282 | 0.0369 | 0.051 | 0.11 | 0.272 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.103 | 0.107 | 0.124 | 0.208 | 0.589 |
| ring centroid \|Δz\|  [length] | 0.016 | 0.0207 | 0.016 | 0.112 | 0.286 |
| ring radius \|ΔR\|  [length] | 0.0091 | 0.00483 | 0.0123 | 0.0511 | 0.218 |
| core-thickness ratio pred/true | 1.12 | 1.28 | 1.72 | 2.39 | 10 |
| core thickness, prediction  [length] | 0.0773 | 0.0887 | 0.106 | 0.146 | 0.514 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.00891 | 0.0193 | 0.0395 | 0.0815 | 0.273 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.00995 | 0.0276 | 0.0465 | 0.167 | 0.296 |
| rollout grid velocity relL2 | 0.0958 | 0.16 | 0.274 | 0.604 | 0.969 |
| rollout grid vorticity relL2 | 0.254 | 0.396 | 0.391 | 0.983 | 1.2 |
| centred linear-impulse drift vs truth | 5.72e-05 | 0.000148 | 0.000192 | 0.000255 | 0.000555 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 6.52e-09 | 7.48e-09 | 1.82e-08 | 2.15e-08 | 8.71e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.233 | 0.521 | 0.927 (n=3/4) | 1.23 (n=3/4) | 1.9 (n=3/4) |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.341 | 0.69 | 1.13 (n=3/4) | 1.48 (n=3/4) | 2.27 (n=3/4) |
| ring centroid \|Δz\|  [length] | 0.27 | 0.556 | 1.08 (n=3/4) | 1.46 (n=3/4) | 2.21 (n=3/4) |
| ring radius \|ΔR\|  [length] | 0.0372 | 0.0539 | 0.0471 (n=3/4) | 0.0282 (n=3/4) | 0.0806 (n=3/4) |
| core-thickness ratio pred/true | 2.12 | 3.66 | 4.88 (n=3/4) | 5.94 (n=3/4) | 7.89 (n=3/4) |
| core thickness, prediction  [length] | 0.187 | 0.316 | 0.318 (n=3/4) | 0.372 (n=3/4) | 0.441 (n=3/4) |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.104 | 0.154 | 0.142 (n=3/4) | 0.16 (n=3/4) | 0.194 (n=3/4) |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.14 | 0.215 | 0.144 (n=3/4) | 0.176 (n=3/4) | 0.192 (n=3/4) |
| rollout grid velocity relL2 | 0.703 | 0.829 | 0.83 (n=3/4) | 0.752 (n=3/4) | 0.777 (n=3/4) |
| rollout grid vorticity relL2 | 3.68 | 1.82 | 1.79 (n=3/4) | 1.81 (n=3/4) | 6.39 (n=3/4) |
| centred linear-impulse drift vs truth | 0.000975 | 0.0021 | 0.00398 (n=3/4) | 0.00504 (n=3/4) | 0.0067 (n=3/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 1.05e-08 | 9.78e-09 | 1.61e-08 (n=3/4) | 1.26e-08 (n=3/4) | 2.75e-08 (n=3/4) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.25 | 0.25 | 0.25 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.026 [1.04] | 0.135 [4.18] | 0.439 [8.80] | 1.04 | 3.18 | 11.80 | 0.107 | 0.521 | 1.059 |
| leapfrog_N160_d2p000_g0p500 | val | 0.054 [0.77] | 0.181 [2.37] | 0.920 [4.81] | 1.14 | 1.73 | 3.33 | 0.518 | 0.677 | 1.362 |
| leapfrog_N320_d0p750_g1p000 | val | 0.028 [1.33] | 0.221 [4.91] | - [10.22] | 1.06 | 4.28 | - | 0.135 | 0.750 | - |
| leapfrog_N640_d0p750_g1p000 | val | 0.026 [1.33] | 0.213 [4.91] | - [10.21] | 1.06 | 4.24 | - | 0.140 | 0.868 | - |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.029 [0.71] | 0.058 [3.91] | 0.229 [8.68] | 1.11 | 1.77 | 7.42 | 0.095 | 0.263 | 0.877 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.027 [0.93] | 0.044 [4.00] | 0.315 [8.78] | 1.13 | 1.67 | 12.63 | 0.096 | 0.285 | 1.061 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.703 [1.09] | 2.529 [3.39] | 5.336 [6.88] | 4.31 | 11.42 | 18.95 | 1.065 | 1.052 | 1.050 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.051 [0.72] | 0.150 [1.62] | 0.207 [3.34] | 1.23 | 1.87 | 3.51 | 0.384 | 0.915 | 0.402 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.110 [0.53] | - [1.89] | - [3.94] | 1.90 | - | - | 0.868 | - | - |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.029 [1.35] | 0.077 [4.59] | 0.510 [9.40] | 1.04 | 1.45 | 18.54 | 0.118 | 0.413 | 0.813 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.068 [0.23] | 0.104 [0.78] | 0.152 [1.64] | 1.05 | 1.35 | 1.22 | 0.497 | 0.523 | 0.877 |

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
