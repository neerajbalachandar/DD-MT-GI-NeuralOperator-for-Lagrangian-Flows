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
| rollout steps completed | 179 | 180 | 161.8 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0335 | 0.0833 | 0.198 | 0.416 | 0.902 (n=3/4) |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.105 | 0.166 | 0.367 | 0.718 | 1.55 (n=3/4) |
| ring centroid \|Δz\|  [length] | 0.0147 | 0.0481 | 0.135 | 0.202 | 0.387 (n=3/4) |
| ring radius \|ΔR\|  [length] | 0.00882 | 0.0225 | 0.0852 | 0.228 | 0.563 (n=3/4) |
| core-thickness ratio pred/true | 1.26 | 1.85 | 4.04 | 9.09 | 26.2 (n=3/4) |
| core thickness, prediction  [length] | 0.0845 | 0.126 | 0.261 | 0.58 | 1.49 (n=3/4) |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0132 | 0.0541 | 0.152 | 0.376 | 1.02 (n=3/4) |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0193 | 0.121 | 0.292 | 0.598 | 0.799 (n=3/4) |
| rollout grid velocity relL2 | 0.169 | 0.4 | 0.688 | 0.945 | 1.13 (n=3/4) |
| rollout grid vorticity relL2 | 0.295 | 2.25 | 3.01 | 2.68 | 1.55 (n=3/4) |
| centred linear-impulse drift vs truth | 0.0127 | 0.0439 | 0.165 | 0.336 | 0.641 (n=3/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00344 | 0.0271 | 0.0667 | 0.082 | 0.0789 (n=3/4) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.25 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0354 | 0.0888 | 0.259 | 0.477 | 1.01 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.086 | 0.187 | 0.374 | 0.731 | 1.84 |
| ring centroid \|Δz\|  [length] | 0.0293 | 0.13 | 0.26 | 0.422 | 1.28 |
| ring radius \|ΔR\|  [length] | 0.0101 | 0.0114 | 0.0201 | 0.0429 | 0.423 |
| core-thickness ratio pred/true | 1.31 | 1.8 | 3.19 | 5.89 | 24.1 |
| core thickness, prediction  [length] | 0.0898 | 0.121 | 0.193 | 0.358 | 1.23 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.00947 | 0.0397 | 0.103 | 0.242 | 0.776 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.00868 | 0.074 | 0.277 | 0.578 | 1.05 |
| rollout grid velocity relL2 | 0.126 | 0.46 | 0.808 | 0.982 | 1.14 |
| rollout grid vorticity relL2 | 0.351 | 0.899 | 1.08 | 1.12 | 1.12 |
| centred linear-impulse drift vs truth | 0.00362 | 0.0377 | 0.0964 | 0.193 | 0.378 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00567 | 0.0322 | 0.0523 | 0.0853 | 0.0542 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.242 | 0.54 | 0.871 | 0.454 (n=3/4) | 0.334 (n=2/4) |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.353 | 0.714 | 1.11 | 0.667 (n=3/4) | 0.56 (n=2/4) |
| ring centroid \|Δz\|  [length] | 0.304 | 0.545 | 0.792 | 0.238 (n=3/4) | 0.29 (n=2/4) |
| ring radius \|ΔR\|  [length] | 0.0338 | 0.0724 | 0.0914 | 0.243 (n=3/4) | 0.0888 (n=2/4) |
| core-thickness ratio pred/true | 2.05 | 3.98 | 6.04 | 6.92 (n=3/4) | 6.4 (n=2/4) |
| core thickness, prediction  [length] | 0.184 | 0.37 | 0.597 | 0.844 (n=3/4) | 0.43 (n=2/4) |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.1 | 0.224 | 0.381 | 0.568 (n=3/4) | 0.227 (n=2/4) |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.107 | 0.298 | 0.412 | 0.46 (n=3/4) | 0.443 (n=2/4) |
| rollout grid velocity relL2 | 0.691 | 0.791 | 0.891 | 0.852 (n=3/4) | 0.997 (n=2/4) |
| rollout grid vorticity relL2 | 3.75 | 1.59 | 2.65 | 1.49 (n=3/4) | 3.52 (n=2/4) |
| centred linear-impulse drift vs truth | 0.178 | 0.292 | 0.378 | 0.36 (n=3/4) | 0.245 (n=2/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.0532 | 0.0845 | 0.0702 | 0.0731 (n=3/4) | 0.0383 (n=2/4) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.25 | 0.50 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.028 [1.04] | 0.154 [4.18] | 0.928 [8.80] | 1.21 | 3.91 | 27.16 | 0.101 | 0.565 | 1.199 |
| leapfrog_N160_d2p000_g0p500 | val | 0.045 [0.77] | 0.147 [2.37] | 0.615 [4.81] | 1.29 | 2.46 | 10.64 | 0.364 | 0.650 | 1.100 |
| leapfrog_N320_d0p750_g1p000 | val | 0.031 [1.33] | 0.246 [4.91] | 1.164 [10.22] | 1.27 | 4.90 | 40.92 | 0.093 | 0.736 | 1.104 |
| leapfrog_N640_d0p750_g1p000 | val | 0.030 [1.33] | 0.245 [4.91] | - [10.21] | 1.27 | 4.89 | - | 0.118 | 0.803 | - |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.037 [0.71] | 0.285 [3.91] | 1.179 [8.68] | 1.30 | 3.35 | 21.88 | 0.131 | 0.841 | 1.116 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.033 [0.93] | 0.234 [4.00] | 0.844 [8.78] | 1.31 | 3.04 | 26.28 | 0.122 | 0.775 | 1.163 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.694 [1.09] | 2.486 [3.39] | - [6.88] | 3.79 | 9.94 | - | 1.073 | 1.071 | - |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.050 [0.72] | 0.167 [1.62] | 0.557 [3.34] | 1.36 | 2.59 | 11.45 | 0.367 | 0.856 | 1.259 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.154 [0.53] | 0.736 [1.89] | - [3.94] | 1.97 | 10.24 | - | 0.821 | 1.147 | - |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.031 [1.35] | 0.277 [4.59] | 0.906 [9.40] | 1.24 | 3.14 | 33.77 | 0.100 | 0.698 | 1.003 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.069 [0.23] | 0.095 [0.78] | 0.111 [1.64] | 1.07 | 1.38 | 1.35 | 0.503 | 0.490 | 0.735 |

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
