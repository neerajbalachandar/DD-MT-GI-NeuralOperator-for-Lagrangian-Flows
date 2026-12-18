# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/runs/ablation_mean_encoder/best_model.pt` (epoch 46), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 0.2001 | 0.07237 | 0.5056 |
| TF grid vorticity relL2 | 0.1016 | 0.05119 | 0.6531 |
| TF velocity error share: vortex region | 0.1636 | 0.05207 | 0.3932 |
| TF velocity error share: far field | 0.1103 | 0.05006 | 0.3138 |
| TF particle velocity relL2 | 0.1187 | 0.03659 | 0.304 |
| TF particle velocity-gradient relL2 | 0.05327 | 0.02964 | 0.2475 |
| TF particle circulation-rate relL2 | 0.1346 | 0.07783 | 0.5967 |
| rollout steps completed | 180 | 180 | 162.2 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.176 | 0.405 | 0.529 | 0.754 | 1.4 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.29 | 0.616 | 0.886 | 1.24 | 2.24 |
| ring centroid \|Δz\|  [length] | 0.232 | 0.55 | 0.734 | 1.04 | 2.03 |
| ring radius \|ΔR\|  [length] | 0.0997 | 0.104 | 0.233 | 0.208 | 0.363 |
| core-thickness ratio pred/true | 1.16 | 2.36 | 5.19 | 9.87 | 23.8 |
| core thickness, prediction  [length] | 0.0783 | 0.16 | 0.335 | 0.619 | 1.35 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0311 | 0.101 | 0.215 | 0.41 | 0.904 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0388 | 0.12 | 0.201 | 0.263 | 0.506 |
| rollout grid velocity relL2 | 0.681 | 0.815 | 0.939 | 1.03 | 1.22 |
| rollout grid vorticity relL2 | 1.25 | 2.94 | 9.27 | 4.57 | 35.1 |
| centred linear-impulse drift vs truth | 0.0345 | 0.0957 | 0.19 | 0.357 | 0.718 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00886 | 0.0279 | 0.0452 | 0.119 | 0.167 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0776 | 0.288 | 0.294 | 0.326 | 0.679 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.144 | 0.408 | 0.411 | 0.538 | 1.44 |
| ring centroid \|Δz\|  [length] | 0.0874 | 0.35 | 0.308 | 0.18 | 0.723 |
| ring radius \|ΔR\|  [length] | 0.0593 | 0.092 | 0.141 | 0.216 | 0.283 |
| core-thickness ratio pred/true | 0.991 | 1.33 | 3.36 | 7.05 | 22.9 |
| core thickness, prediction  [length] | 0.0686 | 0.0893 | 0.206 | 0.437 | 1.12 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.0204 | 0.0464 | 0.135 | 0.283 | 0.889 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.031 | 0.122 | 0.206 | 0.271 | 0.615 |
| rollout grid velocity relL2 | 0.428 | 0.752 | 0.861 | 0.837 | 0.976 |
| rollout grid vorticity relL2 | 1.17 | 2.12 | 1.57 | 1.35 | 1.21 |
| centred linear-impulse drift vs truth | 0.0128 | 0.0624 | 0.142 | 0.276 | 0.53 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00252 | 0.0163 | 0.0503 | 0.0658 | 0.0543 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.333 | 0.686 | 0.944 | 1.2 | 2.22 (n=2/4) |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.454 | 0.895 | 1.27 | 1.68 | 3.2 (n=2/4) |
| ring centroid \|Δz\|  [length] | 0.451 | 0.911 | 1.3 | 1.74 | 3.01 (n=2/4) |
| ring radius \|ΔR\|  [length] | 0.0287 | 0.0477 | 0.0633 | 0.0892 | 0.146 (n=2/4) |
| core-thickness ratio pred/true | 1.95 | 3.89 | 5.79 | 7.8 | 12.8 (n=2/4) |
| core thickness, prediction  [length] | 0.176 | 0.326 | 0.467 | 0.612 | 0.696 (n=2/4) |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0934 | 0.179 | 0.256 | 0.34 | 0.291 (n=2/4) |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.0718 | 0.133 | 0.188 | 0.225 | 0.198 (n=2/4) |
| rollout grid velocity relL2 | 0.865 | 0.904 | 0.901 | 0.947 | 1.13 (n=2/4) |
| rollout grid vorticity relL2 | 4.68 | 2.14 | 1.67 | 1.96 | 17.3 (n=2/4) |
| centred linear-impulse drift vs truth | 0.207 | 0.327 | 0.335 | 0.385 | 0.475 (n=2/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.0328 | 0.0712 | 0.0866 | 0.0768 | 0.0891 (n=2/4) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.50 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.079 [1.04] | 0.235 [4.18] | 0.886 [8.80] | 1.05 | 3.83 | 20.79 | 0.573 | 0.802 | 1.042 |
| leapfrog_N160_d2p000_g0p500 | val | 0.169 [0.77] | 0.487 [2.37] | 0.871 [4.81] | 1.27 | 4.66 | 19.89 | 0.950 | 1.068 | 1.247 |
| leapfrog_N320_d0p750_g1p000 | val | 0.093 [1.33] | 0.404 [4.91] | 1.257 [10.22] | 0.94 | 3.96 | 25.92 | 0.363 | 0.878 | 1.083 |
| leapfrog_N640_d0p750_g1p000 | val | 0.364 [1.33] | 0.990 [4.91] | 2.599 [10.21] | 1.38 | 8.29 | 28.67 | 0.839 | 1.009 | 1.525 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.098 [0.71] | 0.428 [3.91] | 0.759 [8.68] | 1.09 | 3.93 | 24.42 | 0.481 | 0.901 | 1.011 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.057 [0.93] | 0.161 [4.00] | 0.599 [8.78] | 0.89 | 2.78 | 21.46 | 0.375 | 0.822 | 0.940 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.800 [1.09] | 2.282 [3.39] | 4.296 [6.88] | 3.46 | 12.62 | 23.87 | 1.122 | 1.200 | 1.452 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.105 [0.72] | 0.229 [1.62] | - [3.34] | 1.40 | 4.53 | - | 0.892 | 0.926 | - |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.363 [0.53] | 1.181 [1.89] | - [3.94] | 1.93 | 4.70 | - | 0.930 | 1.026 | - |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.031 [1.35] | 0.315 [4.59] | 0.864 [9.40] | 0.89 | 4.88 | 28.82 | 0.192 | 0.805 | 0.971 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.065 [0.23] | 0.083 [0.78] | 0.152 [1.64] | 1.00 | 1.29 | 1.71 | 0.517 | 0.451 | 0.802 |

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
