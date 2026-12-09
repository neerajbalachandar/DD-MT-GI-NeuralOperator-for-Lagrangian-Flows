# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/runs/ablation_no_near_field/best_model.pt` (epoch 56), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 0.07863 | 0.06308 | 0.4011 |
| TF grid vorticity relL2 | 0.1533 | 0.1193 | 0.6393 |
| TF velocity error share: vortex region | 0.06472 | 0.04806 | 0.2907 |
| TF velocity error share: far field | 0.04258 | 0.04035 | 0.2656 |
| TF particle velocity relL2 | 0.07165 | 0.0691 | 0.3619 |
| TF particle velocity-gradient relL2 | 0.1309 | 0.1197 | 0.5594 |
| TF particle circulation-rate relL2 | 0.1187 | 0.1347 | 0.7027 |
| rollout steps completed | 180 | 180 | 152.2 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0503 | 0.162 | 0.256 | 0.402 | 0.976 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.113 | 0.243 | 0.385 | 0.64 | 1.61 |
| ring centroid \|Δz\|  [length] | 0.0477 | 0.175 | 0.204 | 0.307 | 0.522 |
| ring radius \|ΔR\|  [length] | 0.0272 | 0.0281 | 0.11 | 0.204 | 0.681 |
| core-thickness ratio pred/true | 0.97 | 1.36 | 3.29 | 6.73 | 28.8 |
| core thickness, prediction  [length] | 0.0652 | 0.0931 | 0.214 | 0.433 | 1.6 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0233 | 0.0576 | 0.138 | 0.316 | 1.21 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0201 | 0.0915 | 0.18 | 0.446 | 0.774 |
| rollout grid velocity relL2 | 0.36 | 0.574 | 0.8 | 1.14 | 1.18 |
| rollout grid vorticity relL2 | 0.572 | 2.37 | 7.86 | 8 | 5.92 |
| centred linear-impulse drift vs truth | 0.0362 | 0.0435 | 0.0589 | 0.225 | 0.785 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00388 | 0.00593 | 0.00929 | 0.0286 | 0.108 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0435 | 0.129 | 0.117 | 0.171 | 0.447 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.105 | 0.193 | 0.186 | 0.261 | 0.871 |
| ring centroid \|Δz\|  [length] | 0.0515 | 0.141 | 0.0478 | 0.129 | 0.475 |
| ring radius \|ΔR\|  [length] | 0.0271 | 0.0145 | 0.0134 | 0.0218 | 0.232 |
| core-thickness ratio pred/true | 0.948 | 1.09 | 1.16 | 1.64 | 17.1 |
| core thickness, prediction  [length] | 0.0656 | 0.0777 | 0.0706 | 0.0989 | 0.784 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.0155 | 0.0415 | 0.0408 | 0.0682 | 0.724 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.0202 | 0.0666 | 0.198 | 0.173 | 0.327 |
| rollout grid velocity relL2 | 0.25 | 0.41 | 0.612 | 0.679 | 0.987 |
| rollout grid vorticity relL2 | 0.507 | 1.37 | 1.2 | 1.18 | 1.12 |
| centred linear-impulse drift vs truth | 0.00699 | 0.033 | 0.0172 | 0.0414 | 0.381 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00478 | 0.00628 | 0.00388 | 0.0121 | 0.0352 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.285 | 0.626 | 0.375 (n=3/4) | 0.545 (n=3/4) | 0.802 (n=3/4) |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.416 | 0.821 | 0.575 (n=3/4) | 0.734 (n=3/4) | 1.11 (n=3/4) |
| ring centroid \|Δz\|  [length] | 0.351 | 0.804 | 0.598 (n=3/4) | 0.757 (n=3/4) | 1.21 (n=3/4) |
| ring radius \|ΔR\|  [length] | 0.0381 | 0.0729 | 0.104 (n=3/4) | 0.142 (n=3/4) | 0.233 (n=3/4) |
| core-thickness ratio pred/true | 2.29 | 3.06 | 2.14 (n=3/4) | 3.45 (n=3/4) | 7.22 (n=3/4) |
| core thickness, prediction  [length] | 0.191 | 0.249 | 0.23 (n=3/4) | 0.378 (n=3/4) | 0.665 (n=3/4) |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0977 | 0.141 | 0.137 (n=3/4) | 0.249 (n=3/4) | 0.442 (n=3/4) |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.0917 | 0.197 | 0.221 (n=3/4) | 0.321 (n=3/4) | 0.398 (n=3/4) |
| rollout grid velocity relL2 | 0.863 | 0.913 | 0.867 (n=3/4) | 0.976 (n=3/4) | 1.04 (n=3/4) |
| rollout grid vorticity relL2 | 3.38 | 1.57 | 2.51 (n=3/4) | 2.84 (n=3/4) | 6.45 (n=3/4) |
| centred linear-impulse drift vs truth | 0.528 | 0.672 | 0.0937 (n=3/4) | 0.181 (n=3/4) | 0.286 (n=3/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.0548 | 0.0736 | 0.0224 (n=3/4) | 0.0444 (n=3/4) | 0.0724 (n=3/4) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.25 | 0.25 | 0.25 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.033 [1.04] | 0.158 [4.18] | 0.908 [8.80] | 0.94 | 3.41 | 21.04 | 0.150 | 0.678 | 1.314 |
| leapfrog_N160_d2p000_g0p500 | val | 0.100 [0.77] | 0.506 [2.37] | 0.612 [4.81] | 0.98 | 2.15 | 6.62 | 0.855 | 1.066 | 1.273 |
| leapfrog_N320_d0p750_g1p000 | val | 0.035 [1.33] | 0.182 [4.91] | 1.239 [10.22] | 0.98 | 3.84 | 44.91 | 0.209 | 0.715 | 1.174 |
| leapfrog_N640_d0p750_g1p000 | val | 0.033 [1.33] | 0.178 [4.91] | 1.146 [10.21] | 0.98 | 3.75 | 42.62 | 0.224 | 0.740 | 0.969 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.045 [0.71] | 0.156 [3.91] | 0.503 [8.68] | 0.98 | 1.35 | 23.26 | 0.215 | 0.740 | 0.925 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.042 [0.93] | 0.077 [4.00] | 0.392 [8.78] | 0.91 | 0.98 | 10.90 | 0.286 | 0.485 | 1.048 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.880 [1.09] | - [3.39] | - [6.88] | 5.47 | - | - | 1.199 | - | - |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.115 [0.72] | 0.513 [1.62] | 0.703 [3.34] | 1.20 | 2.17 | 12.67 | 0.963 | 1.215 | 1.272 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.072 [0.53] | 0.555 [1.89] | 1.608 [3.94] | 1.56 | 3.24 | 7.83 | 0.740 | 1.073 | 1.138 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.028 [1.35] | 0.111 [4.59] | 0.353 [9.40] | 0.85 | 0.83 | 11.06 | 0.122 | 0.538 | 0.972 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.075 [0.23] | 0.056 [0.78] | 0.095 [1.64] | 0.93 | 1.01 | 1.16 | 0.551 | 0.313 | 0.703 |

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
