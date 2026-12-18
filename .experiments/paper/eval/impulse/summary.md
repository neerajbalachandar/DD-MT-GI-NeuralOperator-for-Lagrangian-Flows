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
| rollout steps completed | 121.8 | 139.5 | 146.5 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0335 | 0.0832 | 0.183 | 0.342 (n=1/4) | 0.782 (n=1/4) |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0871 | 0.157 | 0.347 | 0.434 (n=1/4) | 1.06 (n=1/4) |
| ring centroid \|Δz\|  [length] | 0.0348 | 0.0668 | 0.209 | 0.383 (n=1/4) | 0.985 (n=1/4) |
| ring radius \|ΔR\|  [length] | 0.0104 | 0.0205 | 0.117 | 0.186 (n=1/4) | 0.204 (n=1/4) |
| core-thickness ratio pred/true | 1.08 | 1.58 | 3.58 | 3.12 (n=1/4) | 7.99 (n=1/4) |
| core thickness, prediction  [length] | 0.0724 | 0.107 | 0.232 | 0.203 (n=1/4) | 0.5 (n=1/4) |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.013 | 0.0515 | 0.131 | 0.126 (n=1/4) | 0.387 (n=1/4) |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0174 | 0.0451 | 0.172 | 0.371 (n=1/4) | 0.592 (n=1/4) |
| rollout grid velocity relL2 | 0.225 | 0.475 | 0.708 | 1.09 (n=1/4) | 1.22 (n=1/4) |
| rollout grid vorticity relL2 | 0.428 | 1.33 | 3 | 8.92 (n=1/4) | 1.11 (n=1/4) |
| centred linear-impulse drift vs truth | 0.00345 | 0.0137 | 0.233 | 0.183 (n=1/4) | 0.272 (n=1/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.0017 | 0.00416 | 0.0366 | 0.0303 (n=1/4) | 0.0275 (n=1/4) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.75 | 0.75 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0282 | 0.0438 | 0.0908 | 0.309 | - (n=0/2) |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.103 | 0.114 | 0.173 | 0.437 | - (n=0/2) |
| ring centroid \|Δz\|  [length] | 0.016 | 0.0211 | 0.0596 | 0.292 | - (n=0/2) |
| ring radius \|ΔR\|  [length] | 0.00929 | 0.0232 | 0.0399 | 0.189 | - (n=0/2) |
| core-thickness ratio pred/true | 1.12 | 1.43 | 2.41 | 4.06 | - (n=0/2) |
| core thickness, prediction  [length] | 0.0775 | 0.0988 | 0.149 | 0.241 | - (n=0/2) |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.00989 | 0.0361 | 0.0839 | 0.16 | - (n=0/2) |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.0155 | 0.0671 | 0.109 | 0.365 | - (n=0/2) |
| rollout grid velocity relL2 | 0.0964 | 0.217 | 0.5 | 0.813 | - (n=0/2) |
| rollout grid vorticity relL2 | 0.255 | 0.571 | 0.834 | 1.06 | - (n=0/2) |
| centred linear-impulse drift vs truth | 0.00719 | 0.0392 | 0.0329 | 0.134 | - (n=0/2) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00337 | 0.0111 | 0.00615 | 0.0205 | - (n=0/2) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.231 | 0.609 (n=3/4) | 0.892 (n=3/4) | 1.15 (n=3/4) | 1.84 (n=3/4) |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.337 | 0.775 (n=3/4) | 1.16 (n=3/4) | 1.54 (n=3/4) | 2.45 (n=3/4) |
| ring centroid \|Δz\|  [length] | 0.274 | 0.698 (n=3/4) | 1.09 (n=3/4) | 1.51 (n=3/4) | 2.42 (n=3/4) |
| ring radius \|ΔR\|  [length] | 0.0364 | 0.0429 (n=3/4) | 0.0509 (n=3/4) | 0.0982 (n=3/4) | 0.183 (n=3/4) |
| core-thickness ratio pred/true | 1.89 | 3.77 (n=3/4) | 5.51 (n=3/4) | 7.37 (n=3/4) | 11.5 (n=3/4) |
| core thickness, prediction  [length] | 0.17 | 0.257 (n=3/4) | 0.357 (n=3/4) | 0.461 (n=3/4) | 0.643 (n=3/4) |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0912 | 0.134 (n=3/4) | 0.17 (n=3/4) | 0.231 (n=3/4) | 0.343 (n=3/4) |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.0865 | 0.0813 (n=3/4) | 0.145 (n=3/4) | 0.19 (n=3/4) | 0.32 (n=3/4) |
| rollout grid velocity relL2 | 0.702 | 0.758 (n=3/4) | 0.82 (n=3/4) | 0.697 (n=3/4) | 0.966 (n=3/4) |
| rollout grid vorticity relL2 | 4.22 | 2.11 (n=3/4) | 1.8 (n=3/4) | 1.55 (n=3/4) | 17.2 (n=3/4) |
| centred linear-impulse drift vs truth | 0.0727 | 0.0851 (n=3/4) | 0.123 (n=3/4) | 0.207 (n=3/4) | 0.494 (n=3/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.0298 | 0.043 (n=3/4) | 0.0337 (n=3/4) | 0.0534 (n=3/4) | 0.0984 (n=3/4) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.25 | 0.25 | 0.25 | 0.25 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.026 [1.04] | 0.118 [4.18] | - [8.80] | 1.04 | 2.86 | - | 0.107 | 0.498 | - |
| leapfrog_N160_d2p000_g0p500 | val | 0.054 [0.77] | 0.184 [2.37] | 0.782 [4.81] | 1.15 | 2.53 | 7.99 | 0.522 | 0.667 | 1.220 |
| leapfrog_N320_d0p750_g1p000 | val | 0.028 [1.33] | 0.217 [4.91] | - [10.22] | 1.06 | 4.55 | - | 0.133 | 0.769 | - |
| leapfrog_N640_d0p750_g1p000 | val | 0.026 [1.33] | 0.214 [4.91] | - [10.21] | 1.06 | 4.39 | - | 0.139 | 0.898 | - |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.030 [0.71] | 0.109 [3.91] | - [8.68] | 1.11 | 2.74 | - | 0.096 | 0.519 | - |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.027 [0.93] | 0.073 [4.00] | - [8.78] | 1.13 | 2.07 | - | 0.097 | 0.481 | - |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.699 [1.09] | 2.422 [3.39] | 4.925 [6.88] | 3.46 | 12.42 | 26.11 | 1.069 | 1.075 | 1.097 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.051 [0.72] | 0.150 [1.62] | 0.452 [3.34] | 1.26 | 2.74 | 7.30 | 0.386 | 0.865 | 0.938 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.106 [0.53] | - [1.89] | - [3.94] | 1.80 | - | - | 0.856 | - | - |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.029 [1.35] | 0.110 [4.59] | - [9.40] | 1.04 | 1.65 | - | 0.114 | 0.504 | - |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.068 [0.23] | 0.104 [0.78] | 0.139 [1.64] | 1.05 | 1.35 | 1.10 | 0.497 | 0.520 | 0.864 |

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
