# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/ablation_no_near_field_ft/best_model.pt` (epoch 14), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 0.0806 | 0.06597 | 0.4011 |
| TF grid vorticity relL2 | 0.1617 | 0.1173 | 0.6603 |
| TF velocity error share: vortex region | 0.06941 | 0.05412 | 0.335 |
| TF velocity error share: far field | 0.03929 | 0.03733 | 0.2018 |
| TF particle velocity relL2 | 0.07349 | 0.07203 | 0.3638 |
| TF particle velocity-gradient relL2 | 0.1304 | 0.1185 | 0.564 |
| TF particle circulation-rate relL2 | 0.1185 | 0.135 | 0.6963 |
| rollout steps completed | 180 | 180 | 159 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0543 | 0.195 | 0.301 | 0.386 | 0.786 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.104 | 0.27 | 0.399 | 0.57 | 1.26 |
| ring centroid \|Δz\|  [length] | 0.0647 | 0.208 | 0.299 | 0.42 | 0.55 |
| ring radius \|ΔR\|  [length] | 0.0272 | 0.0353 | 0.0831 | 0.116 | 0.302 |
| core-thickness ratio pred/true | 0.74 | 1.7 | 2.6 | 4.14 | 21.3 |
| core thickness, prediction  [length] | 0.0498 | 0.114 | 0.167 | 0.264 | 1.18 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0159 | 0.0739 | 0.11 | 0.148 | 0.987 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0232 | 0.0802 | 0.192 | 0.316 | 0.763 |
| rollout grid velocity relL2 | 0.401 | 0.657 | 0.863 | 1.09 | 1.1 |
| rollout grid vorticity relL2 | 0.631 | 2.69 | 7.72 | 9.95 | 2.38 |
| centred linear-impulse drift vs truth | 0.0369 | 0.0465 | 0.0485 | 0.115 | 0.49 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 5.76e-09 | 6.29e-09 | 8.59e-09 | 7.82e-09 | 1.14e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0407 | 0.187 | 0.0829 | 0.175 | 0.558 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0901 | 0.243 | 0.134 | 0.235 | 1.03 |
| ring centroid \|Δz\|  [length] | 0.0425 | 0.219 | 0.0508 | 0.123 | 0.708 |
| ring radius \|ΔR\|  [length] | 0.0303 | 0.0209 | 0.0402 | 0.0642 | 0.217 |
| core-thickness ratio pred/true | 0.752 | 0.715 | 0.989 | 1.61 | 12.2 |
| core thickness, prediction  [length] | 0.052 | 0.0514 | 0.0613 | 0.0987 | 0.626 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.0123 | 0.0262 | 0.0401 | 0.0751 | 0.565 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.00944 | 0.0384 | 0.0941 | 0.145 | 0.369 |
| rollout grid velocity relL2 | 0.203 | 0.525 | 0.498 | 0.675 | 0.944 |
| rollout grid vorticity relL2 | 0.534 | 1.96 | 0.937 | 1.19 | 1.04 |
| centred linear-impulse drift vs truth | 0.0167 | 0.0199 | 0.0246 | 0.0435 | 0.388 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 4.54e-09 | 7.56e-09 | 7.54e-09 | 6.74e-09 | 1.59e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.293 | 0.621 | 0.94 | 0.466 (n=3/4) | 0.531 (n=3/4) |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.415 | 0.809 | 1.22 | 0.648 (n=3/4) | 0.848 (n=3/4) |
| ring centroid \|Δz\|  [length] | 0.345 | 0.748 | 1.14 | 0.39 (n=3/4) | 0.565 (n=3/4) |
| ring radius \|ΔR\|  [length] | 0.0366 | 0.079 | 0.11 | 0.121 (n=3/4) | 0.183 (n=3/4) |
| core-thickness ratio pred/true | 2.42 | 3.29 | 4.65 | 4.22 (n=3/4) | 6.55 (n=3/4) |
| core thickness, prediction  [length] | 0.195 | 0.277 | 0.413 | 0.536 (n=3/4) | 0.734 (n=3/4) |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.108 | 0.174 | 0.278 | 0.399 (n=3/4) | 0.428 (n=3/4) |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.094 | 0.201 | 0.272 | 0.353 (n=3/4) | 0.384 (n=3/4) |
| rollout grid velocity relL2 | 0.858 | 0.924 | 0.934 | 0.934 (n=3/4) | 1.07 (n=3/4) |
| rollout grid vorticity relL2 | 3.07 | 1.4 | 2.59 | 2.99 (n=3/4) | 9.73 (n=3/4) |
| centred linear-impulse drift vs truth | 0.507 | 0.581 | 0.599 | 0.174 (n=3/4) | 0.413 (n=3/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 9.49e-09 | 1.06e-08 | 8.73e-09 | 8.16e-09 (n=3/4) | 1.39e-08 (n=3/4) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.25 | 0.25 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.033 [1.04] | 0.163 [4.18] | 0.756 [8.80] | 0.67 | 3.01 | 24.13 | 0.163 | 0.606 | 1.169 |
| leapfrog_N160_d2p000_g0p500 | val | 0.106 [0.77] | 0.463 [2.37] | 0.828 [4.81] | 0.80 | 1.13 | 3.63 | 0.883 | 1.019 | 1.214 |
| leapfrog_N320_d0p750_g1p000 | val | 0.040 [1.33] | 0.291 [4.91] | 0.850 [10.22] | 0.74 | 3.12 | 28.52 | 0.278 | 0.925 | 1.157 |
| leapfrog_N640_d0p750_g1p000 | val | 0.039 [1.33] | 0.285 [4.91] | 0.708 [10.21] | 0.74 | 3.14 | 29.08 | 0.282 | 0.900 | 0.876 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.049 [0.71] | 0.074 [3.91] | 0.622 [8.68] | 0.74 | 1.12 | 4.10 | 0.241 | 0.459 | 0.899 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.033 [0.93] | 0.092 [4.00] | 0.495 [8.78] | 0.77 | 0.85 | 20.37 | 0.165 | 0.537 | 0.990 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.918 [1.09] | 2.737 [3.39] | - [6.88] | 6.30 | 10.56 | - | 1.189 | 1.142 | - |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.117 [0.72] | 0.507 [1.62] | 0.496 [3.34] | 1.12 | 1.48 | 6.57 | 0.971 | 1.226 | 1.368 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.060 [0.53] | 0.460 [1.89] | 0.990 [3.94] | 1.35 | 5.64 | 12.11 | 0.710 | 1.045 | 1.082 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.032 [1.35] | 0.073 [4.59] | 0.215 [9.40] | 0.69 | 0.63 | 5.03 | 0.131 | 0.423 | 0.971 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.076 [0.23] | 0.057 [0.78] | 0.106 [1.64] | 0.90 | 0.93 | 0.97 | 0.561 | 0.323 | 0.760 |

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
