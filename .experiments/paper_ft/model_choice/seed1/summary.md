# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/ablation_seed1/best_model.pt` (epoch 80), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (0) training cases | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|---|
| TF grid velocity relL2 | 0.04379 | 0.05624 | 0.04737 | 0.3365 |
| TF grid vorticity relL2 | 0.05946 | 0.08576 | 0.04424 | 0.6146 |
| TF velocity error share: vortex region | 0.03587 | 0.04465 | 0.0372 | 0.286 |
| TF velocity error share: far field | 0.02479 | 0.03317 | 0.02905 | 0.1658 |
| TF particle velocity relL2 | 0.0235 | 0.02777 | 0.02357 | 0.1959 |
| TF particle velocity-gradient relL2 | 0.03364 | 0.03935 | 0.02729 | 0.1857 |
| TF particle circulation-rate relL2 | 0.0655 | 0.06232 | 0.06395 | 0.5651 |
| rollout steps completed | 180 | 180 | 180 | 180 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (0) training cases  (8 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.026 | 0.0426 | 0.0838 | 0.2 | 0.409 |
| persistence baseline: set distance / R0 | 0.984 | 2.18 | 3.64 | 5.06 | 7.97 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0808 | 0.111 | 0.176 | 0.351 | 0.732 |
| ring centroid \|Δz\|  [length] | 0.0152 | 0.0338 | 0.0903 | 0.23 | 0.378 |
| ring radius \|ΔR\|  [length] | 0.00719 | 0.0188 | 0.0381 | 0.0638 | 0.156 |
| core-thickness ratio pred/true | 1.05 | 1.2 | 1.8 | 3.11 | 18 |
| core thickness, prediction  [length] | 0.072 | 0.0812 | 0.119 | 0.195 | 0.497 |
| core thickness, truth  [length] | 0.0682 | 0.0683 | 0.068 | 0.065 | 0.0505 |
| ring asymmetry, prediction  [length] | 0.00696 | 0.0206 | 0.0595 | 0.113 | 0.299 |
| ring asymmetry, truth  [length] | 3.05e-05 | 4.28e-05 | 0.000102 | 0.000245 | 0.000455 |
| ring axis offset, prediction  [length] | 0.00598 | 0.0275 | 0.0859 | 0.186 | 0.423 |
| rollout grid velocity relL2 | 0.103 | 0.197 | 0.429 | 0.71 | 0.89 |
| rollout grid vorticity relL2 | 0.351 | 0.952 | 1.63 | 5.54 | 3.56 |
| centred linear-impulse drift vs truth | 0.00518 | 0.0201 | 0.0416 | 0.0869 | 0.239 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00191 | 0.00489 | 0.0171 | 0.0401 | 0.0884 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0341 | 0.103 | 0.187 | 0.309 | 0.579 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0843 | 0.176 | 0.313 | 0.534 | 1.08 |
| ring centroid \|Δz\|  [length] | 0.0266 | 0.0836 | 0.163 | 0.228 | 0.513 |
| ring radius \|ΔR\|  [length] | 0.013 | 0.033 | 0.0676 | 0.166 | 0.241 |
| core-thickness ratio pred/true | 1.06 | 1.55 | 3.29 | 5.98 | 18.8 |
| core thickness, prediction  [length] | 0.0709 | 0.103 | 0.215 | 0.378 | 1.05 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0119 | 0.0502 | 0.131 | 0.221 | 0.641 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0162 | 0.0785 | 0.201 | 0.394 | 0.657 |
| rollout grid velocity relL2 | 0.239 | 0.481 | 0.686 | 0.913 | 1.01 |
| rollout grid vorticity relL2 | 0.425 | 0.873 | 4.85 | 3.13 | 16.1 |
| centred linear-impulse drift vs truth | 0.0225 | 0.0512 | 0.0956 | 0.173 | 0.448 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00471 | 0.0208 | 0.0553 | 0.0732 | 0.0898 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0265 | 0.0422 | 0.0729 | 0.177 | 0.577 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0934 | 0.116 | 0.156 | 0.285 | 1.1 |
| ring centroid \|Δz\|  [length] | 0.0119 | 0.0293 | 0.0254 | 0.108 | 0.802 |
| ring radius \|ΔR\|  [length] | 0.0105 | 0.00839 | 0.0197 | 0.0479 | 0.161 |
| core-thickness ratio pred/true | 1.07 | 1.3 | 1.99 | 2.81 | 11.1 |
| core thickness, prediction  [length] | 0.0735 | 0.0893 | 0.122 | 0.166 | 0.56 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.009 | 0.0285 | 0.0671 | 0.103 | 0.394 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.00777 | 0.0307 | 0.0849 | 0.239 | 0.545 |
| rollout grid velocity relL2 | 0.106 | 0.211 | 0.41 | 0.677 | 0.974 |
| rollout grid vorticity relL2 | 0.273 | 0.524 | 0.717 | 1.28 | 1.17 |
| centred linear-impulse drift vs truth | 0.0108 | 0.022 | 0.0608 | 0.109 | 0.334 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00382 | 0.00879 | 0.0221 | 0.0406 | 0.108 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.254 | 0.55 | 0.801 | 1.04 | 1.63 |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.368 | 0.723 | 1.06 | 1.4 | 2.19 |
| ring centroid \|Δz\|  [length] | 0.316 | 0.653 | 0.977 | 1.34 | 2.24 |
| ring radius \|ΔR\|  [length] | 0.0686 | 0.119 | 0.125 | 0.152 | 0.228 |
| core-thickness ratio pred/true | 2.01 | 3.46 | 5.26 | 6.96 | 11.3 |
| core thickness, prediction  [length] | 0.184 | 0.315 | 0.473 | 0.616 | 0.921 |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.096 | 0.168 | 0.272 | 0.379 | 0.575 |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.0583 | 0.0655 | 0.115 | 0.18 | 0.343 |
| rollout grid velocity relL2 | 0.749 | 0.927 | 0.918 | 0.918 | 1.04 |
| rollout grid vorticity relL2 | 4.27 | 1.59 | 2.22 | 1.64 | 14.2 |
| centred linear-impulse drift vs truth | 0.138 | 0.238 | 0.331 | 0.412 | 0.612 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.0653 | 0.0604 | 0.0473 | 0.0607 | 0.0866 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| isolated_N320_g20p000_sigma0p080 | train | 0.023 [1.13] | 0.057 [3.51] | 0.685 [7.23] | 1.11 | 2.31 | 74.68 | 0.066 | 0.292 | 0.968 |
| leapfrog_N160_d0p750_g0p500 | train | 0.025 [0.74] | 0.115 [3.62] | 0.360 [7.72] | 1.06 | 1.81 | 7.56 | 0.070 | 0.468 | 0.804 |
| leapfrog_N160_d1p000_g0p750 | train | 0.027 [1.08] | 0.102 [3.86] | 0.322 [8.11] | 1.03 | 1.33 | 7.37 | 0.133 | 0.615 | 0.862 |
| leapfrog_N160_d2p000_g1p000 | train | 0.025 [0.91] | 0.051 [3.29] | 0.457 [7.63] | 1.01 | 1.04 | 17.34 | 0.107 | 0.292 | 0.909 |
| leapfrog_N320_d0p750_g0p750 | train | 0.025 [1.04] | 0.105 [4.18] | 0.499 [8.82] | 1.03 | 3.42 | 13.99 | 0.090 | 0.515 | 1.082 |
| leapfrog_N320_d1p000_g0p500 | train | 0.028 [0.81] | 0.096 [2.77] | 0.355 [7.07] | 1.06 | 1.44 | 8.22 | 0.119 | 0.367 | 0.832 |
| leapfrog_N320_d1p000_g1p000 | train | 0.028 [1.35] | 0.081 [4.60] | 0.332 [9.41] | 1.06 | 1.67 | 8.46 | 0.082 | 0.591 | 0.883 |
| leapfrog_N320_d1p250_g0p750 | train | 0.026 [0.82] | 0.063 [3.26] | 0.259 [7.75] | 1.07 | 1.35 | 6.41 | 0.156 | 0.292 | 0.781 |
| leapfrog_N160_d0p750_g0p750 | val | 0.026 [1.04] | 0.114 [4.18] | 0.454 [8.80] | 1.03 | 3.47 | 12.34 | 0.096 | 0.513 | 0.973 |
| leapfrog_N160_d2p000_g0p500 | val | 0.057 [0.77] | 0.320 [2.37] | 0.527 [4.81] | 1.01 | 1.92 | 11.33 | 0.645 | 0.903 | 1.036 |
| leapfrog_N320_d0p750_g1p000 | val | 0.028 [1.33] | 0.157 [4.91] | 0.763 [10.22] | 1.10 | 3.92 | 26.68 | 0.099 | 0.601 | 1.000 |
| leapfrog_N640_d0p750_g1p000 | val | 0.026 [1.33] | 0.156 [4.91] | 0.570 [10.21] | 1.09 | 3.86 | 24.70 | 0.114 | 0.727 | 1.029 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.027 [0.71] | 0.075 [3.91] | 0.721 [8.68] | 1.08 | 2.13 | 11.65 | 0.096 | 0.362 | 0.983 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.026 [0.93] | 0.071 [4.00] | 0.433 [8.78] | 1.05 | 1.85 | 10.46 | 0.116 | 0.458 | 0.964 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.701 [1.09] | 2.260 [3.39] | 4.807 [6.88] | 3.58 | 10.34 | 21.79 | 1.019 | 1.058 | 1.064 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.069 [0.72] | 0.294 [1.62] | 0.421 [3.34] | 1.27 | 2.70 | 8.95 | 0.575 | 0.994 | 1.132 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.180 [0.53] | 0.544 [1.89] | 1.171 [3.94] | 2.15 | 6.61 | 13.21 | 0.913 | 1.083 | 1.110 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.028 [1.35] | 0.080 [4.59] | 0.321 [9.40] | 1.06 | 1.66 | 8.95 | 0.107 | 0.433 | 0.937 |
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
