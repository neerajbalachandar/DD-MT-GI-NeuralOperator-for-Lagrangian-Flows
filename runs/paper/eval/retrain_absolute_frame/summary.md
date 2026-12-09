# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/runs/ablation_absolute_frame/best_model.pt` (epoch 31), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 0.06099 | 0.05695 | 0.2776 |
| TF grid vorticity relL2 | 0.08422 | 0.06319 | 0.6409 |
| TF velocity error share: vortex region | 0.05223 | 0.04496 | 0.2187 |
| TF velocity error share: far field | 0.03077 | 0.03411 | 0.166 |
| TF particle velocity relL2 | 0.04045 | 0.03402 | 0.1772 |
| TF particle velocity-gradient relL2 | 0.05106 | 0.04181 | 0.2033 |
| TF particle circulation-rate relL2 | 0.07105 | 0.07725 | 0.6071 |
| rollout steps completed | 180 | 180 | 180 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0329 | 0.125 | 0.184 | 0.193 | 0.424 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0939 | 0.204 | 0.389 | 0.429 | 0.81 |
| ring centroid \|Δz\|  [length] | 0.0223 | 0.0981 | 0.206 | 0.19 | 0.418 |
| ring radius \|ΔR\|  [length] | 0.0179 | 0.0264 | 0.136 | 0.212 | 0.234 |
| core-thickness ratio pred/true | 1.01 | 1.84 | 3.76 | 5.07 | 17.4 |
| core thickness, prediction  [length] | 0.0682 | 0.127 | 0.244 | 0.319 | 0.957 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0169 | 0.0753 | 0.145 | 0.149 | 0.473 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0243 | 0.142 | 0.154 | 0.237 | 0.313 |
| rollout grid velocity relL2 | 0.173 | 0.482 | 0.706 | 0.68 | 0.844 |
| rollout grid vorticity relL2 | 0.433 | 1.01 | 6.94 | 1.85 | 16.6 |
| centred linear-impulse drift vs truth | 0.00967 | 0.0156 | 0.0681 | 0.147 | 0.563 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00326 | 0.0131 | 0.0617 | 0.106 | 0.294 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0337 | 0.151 | 0.264 | 0.306 | 0.599 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0916 | 0.22 | 0.357 | 0.691 | 1.27 |
| ring centroid \|Δz\|  [length] | 0.0267 | 0.173 | 0.226 | 0.432 | 0.377 |
| ring radius \|ΔR\|  [length] | 0.0206 | 0.0515 | 0.151 | 0.189 | 0.231 |
| core-thickness ratio pred/true | 0.92 | 1.33 | 3.49 | 6.48 | 22.7 |
| core thickness, prediction  [length] | 0.0635 | 0.0893 | 0.217 | 0.387 | 1.11 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.0144 | 0.0526 | 0.147 | 0.243 | 0.577 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.0103 | 0.0543 | 0.145 | 0.381 | 0.381 |
| rollout grid velocity relL2 | 0.198 | 0.605 | 0.858 | 0.832 | 0.988 |
| rollout grid vorticity relL2 | 0.354 | 1.81 | 1.22 | 1.04 | 1.09 |
| centred linear-impulse drift vs truth | 0.0239 | 0.0807 | 0.189 | 0.253 | 0.651 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.0054 | 0.0277 | 0.0826 | 0.186 | 0.336 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.234 | 0.483 | 0.703 | 0.893 | 1.31 |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.333 | 0.656 | 0.937 | 1.21 | 1.86 |
| ring centroid \|Δz\|  [length] | 0.276 | 0.573 | 0.793 | 1.05 | 1.66 |
| ring radius \|ΔR\|  [length] | 0.0619 | 0.0597 | 0.125 | 0.18 | 0.264 |
| core-thickness ratio pred/true | 1.68 | 2.91 | 4.53 | 6.94 | 11.2 |
| core thickness, prediction  [length] | 0.171 | 0.288 | 0.423 | 0.616 | 0.942 |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0945 | 0.162 | 0.236 | 0.303 | 0.461 |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.0992 | 0.188 | 0.275 | 0.322 | 0.506 |
| rollout grid velocity relL2 | 0.569 | 0.698 | 0.791 | 0.848 | 0.945 |
| rollout grid vorticity relL2 | 2.59 | 1.3 | 1.81 | 1.41 | 20.6 |
| centred linear-impulse drift vs truth | 0.113 | 0.204 | 0.244 | 0.286 | 0.432 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.0403 | 0.0806 | 0.117 | 0.134 | 0.197 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.034 [1.04] | 0.187 [4.18] | 0.329 [8.80] | 0.98 | 3.93 | 12.40 | 0.192 | 0.622 | 0.831 |
| leapfrog_N160_d2p000_g0p500 | val | 0.034 [0.77] | 0.155 [2.37] | 0.564 [4.81] | 0.97 | 2.28 | 7.82 | 0.155 | 0.931 | 1.082 |
| leapfrog_N320_d0p750_g1p000 | val | 0.033 [1.33] | 0.197 [4.91] | 0.413 [10.22] | 1.05 | 4.41 | 23.94 | 0.157 | 0.576 | 0.872 |
| leapfrog_N640_d0p750_g1p000 | val | 0.031 [1.33] | 0.195 [4.91] | 0.391 [10.21] | 1.05 | 4.43 | 25.38 | 0.189 | 0.696 | 0.590 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.035 [0.71] | 0.343 [3.91] | 0.696 [8.68] | 0.92 | 4.08 | 25.40 | 0.183 | 0.973 | 1.021 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.032 [0.93] | 0.185 [4.00] | 0.503 [8.78] | 0.92 | 2.89 | 19.99 | 0.214 | 0.743 | 0.955 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.649 [1.09] | 1.920 [3.39] | 3.639 [6.88] | 2.06 | 7.44 | 16.52 | 0.735 | 0.913 | 1.086 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.034 [0.72] | 0.155 [1.62] | 0.483 [3.34] | 1.05 | 2.94 | 13.03 | 0.154 | 0.616 | 1.066 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.192 [0.53] | 0.639 [1.89] | 1.053 [3.94] | 2.62 | 6.37 | 13.38 | 0.921 | 1.143 | 1.102 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.042 [1.35] | 0.198 [4.59] | 0.394 [9.40] | 0.97 | 2.13 | 13.58 | 0.225 | 0.635 | 0.905 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.061 [0.23] | 0.096 [0.78] | 0.080 [1.64] | 0.98 | 1.37 | 2.03 | 0.468 | 0.492 | 0.526 |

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
