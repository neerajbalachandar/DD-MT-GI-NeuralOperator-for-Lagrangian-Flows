# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/ablation_seed1/best_model.pt` (epoch 80), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (0) training cases | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|---|
| TF grid velocity relL2 | 0.04379 | 0.05624 | 0.04737 | 0.3365 |
| TF grid vorticity relL2 | 0.0535 | 0.07247 | 0.04375 | 0.5797 |
| TF velocity error share: vortex region | 0.03365 | 0.04211 | 0.03406 | 0.2458 |
| TF velocity error share: far field | 0.02774 | 0.03622 | 0.03256 | 0.2239 |
| TF particle velocity relL2 | 0.0235 | 0.02777 | 0.02357 | 0.1959 |
| TF particle velocity-gradient relL2 | 0.03364 | 0.03935 | 0.02729 | 0.1857 |
| TF particle circulation-rate relL2 | 0.0655 | 0.06232 | 0.06394 | 0.5651 |
| rollout steps completed | 180 | 180 | 180 | 180 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (0) training cases  (8 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.026 | 0.0426 | 0.0839 | 0.202 | 0.405 |
| persistence baseline: set distance / R0 | 0.984 | 2.18 | 3.64 | 5.06 | 7.97 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0808 | 0.111 | 0.176 | 0.351 | 0.732 |
| ring centroid \|Δz\|  [length] | 0.0152 | 0.0338 | 0.0898 | 0.232 | 0.387 |
| ring radius \|ΔR\|  [length] | 0.00719 | 0.0188 | 0.038 | 0.0645 | 0.143 |
| core-thickness ratio pred/true | 1.05 | 1.2 | 1.8 | 3.1 | 18.4 |
| core thickness, prediction  [length] | 0.072 | 0.0812 | 0.12 | 0.195 | 0.5 |
| core thickness, truth  [length] | 0.0682 | 0.0683 | 0.068 | 0.065 | 0.0505 |
| ring asymmetry, prediction  [length] | 0.00696 | 0.0206 | 0.0596 | 0.113 | 0.303 |
| ring asymmetry, truth  [length] | 3.05e-05 | 4.28e-05 | 0.000102 | 0.000245 | 0.000455 |
| ring axis offset, prediction  [length] | 0.00598 | 0.0275 | 0.086 | 0.188 | 0.44 |
| rollout grid velocity relL2 | 0.103 | 0.197 | 0.428 | 0.708 | 0.888 |
| rollout grid vorticity relL2 | 0.35 | 0.931 | 1.6 | 5.41 | 3.32 |
| centred linear-impulse drift vs truth | 0.00518 | 0.0201 | 0.0414 | 0.0864 | 0.232 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00191 | 0.00487 | 0.0175 | 0.0398 | 0.0782 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0341 | 0.103 | 0.187 | 0.314 | 0.547 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0843 | 0.176 | 0.312 | 0.537 | 1.06 |
| ring centroid \|Δz\|  [length] | 0.0266 | 0.0836 | 0.163 | 0.229 | 0.511 |
| ring radius \|ΔR\|  [length] | 0.013 | 0.033 | 0.0686 | 0.169 | 0.281 |
| core-thickness ratio pred/true | 1.06 | 1.55 | 3.27 | 5.97 | 17.5 |
| core thickness, prediction  [length] | 0.0709 | 0.103 | 0.214 | 0.377 | 0.988 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0119 | 0.0502 | 0.13 | 0.221 | 0.58 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0163 | 0.0785 | 0.202 | 0.396 | 0.697 |
| rollout grid velocity relL2 | 0.239 | 0.481 | 0.688 | 0.922 | 1.04 |
| rollout grid vorticity relL2 | 0.425 | 0.868 | 4.77 | 3.11 | 18.2 |
| centred linear-impulse drift vs truth | 0.0225 | 0.0513 | 0.0944 | 0.182 | 0.391 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00471 | 0.0208 | 0.0542 | 0.0639 | 0.0927 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0265 | 0.0422 | 0.0734 | 0.176 | 0.571 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0934 | 0.116 | 0.156 | 0.284 | 1.08 |
| ring centroid \|Δz\|  [length] | 0.0119 | 0.0293 | 0.0256 | 0.119 | 0.764 |
| ring radius \|ΔR\|  [length] | 0.0105 | 0.00838 | 0.0198 | 0.0487 | 0.178 |
| core-thickness ratio pred/true | 1.07 | 1.3 | 1.99 | 2.78 | 12.6 |
| core thickness, prediction  [length] | 0.0735 | 0.0893 | 0.122 | 0.164 | 0.636 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.00899 | 0.0285 | 0.0671 | 0.103 | 0.466 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.00777 | 0.0307 | 0.0847 | 0.241 | 0.544 |
| rollout grid velocity relL2 | 0.106 | 0.211 | 0.411 | 0.68 | 0.968 |
| rollout grid vorticity relL2 | 0.273 | 0.524 | 0.712 | 1.22 | 1.06 |
| centred linear-impulse drift vs truth | 0.0108 | 0.022 | 0.06 | 0.109 | 0.333 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00382 | 0.00878 | 0.0216 | 0.0424 | 0.12 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.254 | 0.55 | 0.805 | 1.06 | 1.64 |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.368 | 0.723 | 1.06 | 1.41 | 2.19 |
| ring centroid \|Δz\|  [length] | 0.316 | 0.653 | 0.98 | 1.35 | 2.23 |
| ring radius \|ΔR\|  [length] | 0.0686 | 0.119 | 0.126 | 0.145 | 0.222 |
| core-thickness ratio pred/true | 2.01 | 3.46 | 5.19 | 6.88 | 11.1 |
| core thickness, prediction  [length] | 0.184 | 0.315 | 0.47 | 0.611 | 0.917 |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.096 | 0.168 | 0.269 | 0.367 | 0.564 |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.0583 | 0.0652 | 0.11 | 0.171 | 0.329 |
| rollout grid velocity relL2 | 0.749 | 0.927 | 0.918 | 0.921 | 1.04 |
| rollout grid vorticity relL2 | 4.22 | 1.58 | 2.22 | 1.65 | 11.4 |
| centred linear-impulse drift vs truth | 0.138 | 0.237 | 0.303 | 0.411 | 0.642 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.0653 | 0.0587 | 0.0575 | 0.0544 | 0.0834 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| isolated_N320_g20p000_sigma0p080 | train | 0.023 [1.13] | 0.058 [3.51] | 0.679 [7.23] | 1.11 | 2.32 | 72.21 | 0.066 | 0.291 | 0.972 |
| leapfrog_N160_d0p750_g0p500 | train | 0.025 [0.74] | 0.115 [3.62] | 0.322 [7.72] | 1.06 | 1.81 | 5.93 | 0.070 | 0.465 | 0.802 |
| leapfrog_N160_d1p000_g0p750 | train | 0.027 [1.08] | 0.101 [3.86] | 0.293 [8.11] | 1.03 | 1.33 | 5.97 | 0.133 | 0.615 | 0.801 |
| leapfrog_N160_d2p000_g1p000 | train | 0.025 [0.91] | 0.051 [3.29] | 0.442 [7.63] | 1.01 | 1.04 | 24.10 | 0.107 | 0.290 | 0.874 |
| leapfrog_N320_d0p750_g0p750 | train | 0.025 [1.04] | 0.106 [4.18] | 0.534 [8.82] | 1.03 | 3.42 | 14.77 | 0.090 | 0.516 | 1.084 |
| leapfrog_N320_d1p000_g0p500 | train | 0.028 [0.81] | 0.096 [2.77] | 0.378 [7.07] | 1.06 | 1.44 | 8.89 | 0.119 | 0.367 | 0.905 |
| leapfrog_N320_d1p000_g1p000 | train | 0.028 [1.35] | 0.081 [4.60] | 0.317 [9.41] | 1.06 | 1.67 | 8.70 | 0.082 | 0.592 | 0.829 |
| leapfrog_N320_d1p250_g0p750 | train | 0.026 [0.82] | 0.063 [3.26] | 0.274 [7.75] | 1.07 | 1.35 | 6.63 | 0.156 | 0.290 | 0.834 |
| leapfrog_N160_d0p750_g0p750 | val | 0.026 [1.04] | 0.113 [4.18] | 0.429 [8.80] | 1.03 | 3.46 | 12.29 | 0.096 | 0.515 | 1.004 |
| leapfrog_N160_d2p000_g0p500 | val | 0.057 [0.77] | 0.320 [2.37] | 0.580 [4.81] | 1.01 | 1.92 | 10.82 | 0.645 | 0.903 | 1.121 |
| leapfrog_N320_d0p750_g1p000 | val | 0.028 [1.33] | 0.157 [4.91] | 0.594 [10.22] | 1.10 | 3.83 | 23.44 | 0.099 | 0.604 | 1.012 |
| leapfrog_N640_d0p750_g1p000 | val | 0.026 [1.33] | 0.158 [4.91] | 0.584 [10.21] | 1.09 | 3.88 | 23.43 | 0.114 | 0.729 | 1.024 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.027 [0.71] | 0.076 [3.91] | 0.698 [8.68] | 1.08 | 2.13 | 14.22 | 0.096 | 0.363 | 0.957 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.026 [0.93] | 0.071 [4.00] | 0.444 [8.78] | 1.05 | 1.85 | 11.00 | 0.116 | 0.460 | 0.979 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.701 [1.09] | 2.273 [3.39] | 4.833 [6.88] | 3.58 | 10.07 | 21.23 | 1.019 | 1.060 | 1.076 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.069 [0.72] | 0.295 [1.62] | 0.418 [3.34] | 1.27 | 2.70 | 8.61 | 0.575 | 0.993 | 1.098 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.180 [0.53] | 0.545 [1.89] | 1.174 [3.94] | 2.15 | 6.63 | 13.44 | 0.913 | 1.082 | 1.110 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.028 [1.35] | 0.079 [4.59] | 0.320 [9.40] | 1.06 | 1.66 | 8.67 | 0.107 | 0.433 | 0.941 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.066 [0.23] | 0.105 [0.78] | 0.122 [1.64] | 1.03 | 1.38 | 1.16 | 0.489 | 0.537 | 0.869 |

## Cases per group

* (0) training cases: isolated_N320_g20p000_sigma0p080, leapfrog_N160_d0p750_g0p500, leapfrog_N160_d1p000_g0p750, leapfrog_N160_d2p000_g1p000, leapfrog_N320_d0p750_g0p750, leapfrog_N320_d1p000_g0p500, leapfrog_N320_d1p000_g1p000, leapfrog_N320_d1p250_g0p750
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
