# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/ablation_particle_only_ft/best_model.pt` (epoch 5), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 1.531 | 1.42 | 2.12 |
| TF grid vorticity relL2 | 23.71 | 9.151 | 45.5 |
| TF velocity error share: vortex region | 0.2276 | 0.2271 | 0.4825 |
| TF velocity error share: far field | 1.514 | 1.402 | 2.053 |
| TF particle velocity relL2 | 0.03231 | 0.02021 | 0.2298 |
| TF particle velocity-gradient relL2 | 0.03026 | 0.02024 | 0.4616 |
| TF particle circulation-rate relL2 | 0.06256 | 0.06174 | 0.5435 |
| rollout steps completed | 180 | 180 | 180 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0475 | 0.126 | 0.209 | 0.286 | 0.451 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.114 | 0.197 | 0.287 | 0.436 | 0.795 |
| ring centroid \|Δz\|  [length] | 0.0454 | 0.138 | 0.204 | 0.276 | 0.455 |
| ring radius \|ΔR\|  [length] | 0.0223 | 0.0268 | 0.0605 | 0.105 | 0.212 |
| core-thickness ratio pred/true | 0.931 | 1.06 | 1.8 | 3.2 | 9.36 |
| core thickness, prediction  [length] | 0.0627 | 0.0704 | 0.12 | 0.202 | 0.507 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.00882 | 0.0294 | 0.0675 | 0.105 | 0.31 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0116 | 0.0166 | 0.0381 | 0.0874 | 0.368 |
| rollout grid velocity relL2 | 1.54 | 1.66 | 1.65 | 1.68 | 1.95 |
| rollout grid vorticity relL2 | 4.32 | 15.6 | 27.2 | 25.4 | 325 |
| centred linear-impulse drift vs truth | 0.035 | 0.045 | 0.0687 | 0.116 | 0.33 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 4.54e-09 | 6.14e-09 | 5.74e-09 | 6.5e-09 | 2.08e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0327 | 0.0623 | 0.0636 | 0.195 | 0.5 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0973 | 0.124 | 0.126 | 0.287 | 0.943 |
| ring centroid \|Δz\|  [length] | 0.0346 | 0.0838 | 0.0398 | 0.0958 | 0.547 |
| ring radius \|ΔR\|  [length] | 0.0248 | 0.0124 | 0.0388 | 0.0738 | 0.307 |
| core-thickness ratio pred/true | 0.881 | 0.811 | 1.32 | 4.21 | 13.2 |
| core thickness, prediction  [length] | 0.0609 | 0.0575 | 0.08 | 0.252 | 0.685 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.00693 | 0.0154 | 0.0445 | 0.189 | 0.492 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.00532 | 0.0139 | 0.0409 | 0.0875 | 0.173 |
| rollout grid velocity relL2 | 1.49 | 1.5 | 1.47 | 1.48 | 1.52 |
| rollout grid vorticity relL2 | 5.04 | 5.14 | 3.9 | 4.18 | 3.14 |
| centred linear-impulse drift vs truth | 0.00538 | 0.00867 | 0.0221 | 0.0977 | 0.269 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 4.34e-09 | 6.72e-09 | 4.95e-09 | 1e-08 | 6.17e-09 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.329 | 0.658 | 0.866 | 1.12 | 1.64 |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.453 | 0.904 | 1.36 | 1.79 | 2.68 |
| ring centroid \|Δz\|  [length] | 0.377 | 0.813 | 1.2 | 1.57 | 2.33 |
| ring radius \|ΔR\|  [length] | 0.0837 | 0.113 | 0.137 | 0.121 | 0.217 |
| core-thickness ratio pred/true | 2.26 | 3.81 | 5.72 | 7.51 | 11.2 |
| core thickness, prediction  [length] | 0.195 | 0.315 | 0.49 | 0.652 | 0.913 |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.105 | 0.182 | 0.268 | 0.378 | 0.589 |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.068 | 0.0877 | 0.095 | 0.194 | 0.363 |
| rollout grid velocity relL2 | 2.31 | 2.28 | 2.2 | 2.19 | 2.35 |
| rollout grid vorticity relL2 | 30.7 | 9.43 | 12.7 | 9.42 | 114 |
| centred linear-impulse drift vs truth | 0.353 | 0.441 | 0.522 | 0.534 | 0.564 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 8.27e-09 | 7.23e-09 | 1.09e-08 | 1.21e-08 | 1.52e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.024 [1.04] | 0.137 [4.18] | 0.273 [8.80] | 0.91 | 1.15 | 6.90 | 1.543 | 1.634 | 1.641 |
| leapfrog_N160_d2p000_g0p500 | val | 0.116 [0.77] | 0.482 [2.37] | 0.640 [4.81] | 0.92 | 1.15 | 4.68 | 2.059 | 2.022 | 1.982 |
| leapfrog_N320_d0p750_g1p000 | val | 0.026 [1.33] | 0.112 [4.91] | 0.389 [10.22] | 0.95 | 2.49 | 11.99 | 1.377 | 1.552 | 1.582 |
| leapfrog_N640_d0p750_g1p000 | val | 0.025 [1.33] | 0.104 [4.91] | 0.502 [10.21] | 0.95 | 2.41 | 13.87 | 1.188 | 1.383 | 2.607 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.035 [0.71] | 0.073 [3.91] | 0.670 [8.68] | 0.87 | 1.57 | 17.30 | 1.460 | 1.492 | 1.520 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.031 [0.93] | 0.054 [4.00] | 0.330 [8.78] | 0.89 | 1.07 | 9.04 | 1.518 | 1.441 | 1.529 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.922 [1.09] | 2.485 [3.39] | 4.213 [6.88] | 5.00 | 13.38 | 24.79 | 3.070 | 2.782 | 3.217 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.173 [0.72] | 0.497 [1.62] | 1.338 [3.34] | 1.28 | 2.37 | 5.44 | 2.100 | 2.128 | 2.173 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.158 [0.53] | 0.373 [1.89] | 0.809 [3.94] | 1.87 | 6.16 | 13.57 | 2.205 | 2.046 | 2.068 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.028 [1.35] | 0.077 [4.59] | 0.412 [9.40] | 0.89 | 1.14 | 13.44 | 1.299 | 1.317 | 1.727 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.062 [0.23] | 0.109 [0.78] | 0.192 [1.64] | 0.91 | 0.98 | 0.84 | 1.854 | 1.852 | 1.946 |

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
