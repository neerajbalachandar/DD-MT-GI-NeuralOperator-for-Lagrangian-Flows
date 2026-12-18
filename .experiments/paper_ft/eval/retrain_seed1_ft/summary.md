# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/ablation_seed1_ft/best_model.pt` (epoch 9), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 0.05905 | 0.04904 | 0.3325 |
| TF grid vorticity relL2 | 0.08096 | 0.04364 | 0.642 |
| TF velocity error share: vortex region | 0.04713 | 0.03872 | 0.2822 |
| TF velocity error share: far field | 0.03433 | 0.02984 | 0.1654 |
| TF particle velocity relL2 | 0.0301 | 0.02616 | 0.1916 |
| TF particle velocity-gradient relL2 | 0.0379 | 0.02704 | 0.1994 |
| TF particle circulation-rate relL2 | 0.05786 | 0.06274 | 0.5077 |
| rollout steps completed | 180 | 180 | 180 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0385 | 0.12 | 0.231 | 0.289 | 0.615 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.102 | 0.185 | 0.339 | 0.486 | 0.938 |
| ring centroid \|Δz\|  [length] | 0.0378 | 0.13 | 0.257 | 0.36 | 0.758 |
| ring radius \|ΔR\|  [length] | 0.0169 | 0.0286 | 0.0872 | 0.155 | 0.207 |
| core-thickness ratio pred/true | 0.937 | 1.23 | 2.5 | 3.44 | 8.81 |
| core thickness, prediction  [length] | 0.0629 | 0.0822 | 0.164 | 0.213 | 0.476 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0122 | 0.0403 | 0.107 | 0.116 | 0.248 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.015 | 0.0498 | 0.0958 | 0.119 | 0.323 |
| rollout grid velocity relL2 | 0.299 | 0.536 | 0.692 | 0.861 | 1.08 |
| rollout grid vorticity relL2 | 0.511 | 1.4 | 6.77 | 4.18 | 45.3 |
| centred linear-impulse drift vs truth | 0.029 | 0.0481 | 0.074 | 0.143 | 0.307 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 3.67e-09 | 4.31e-09 | 7.08e-09 | 9.12e-09 | 1.42e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0303 | 0.0956 | 0.0881 | 0.266 | 0.512 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0953 | 0.159 | 0.148 | 0.337 | 1.02 |
| ring centroid \|Δz\|  [length] | 0.0249 | 0.121 | 0.0517 | 0.26 | 0.843 |
| ring radius \|ΔR\|  [length] | 0.0185 | 0.0179 | 0.0517 | 0.113 | 0.289 |
| core-thickness ratio pred/true | 0.869 | 0.859 | 1.47 | 2.53 | 5.55 |
| core thickness, prediction  [length] | 0.0599 | 0.0601 | 0.0888 | 0.151 | 0.276 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.00849 | 0.0175 | 0.049 | 0.107 | 0.209 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.00831 | 0.0262 | 0.0449 | 0.0895 | 0.272 |
| rollout grid velocity relL2 | 0.163 | 0.367 | 0.519 | 0.742 | 0.968 |
| rollout grid vorticity relL2 | 0.462 | 1.45 | 1.14 | 1.25 | 1.4 |
| centred linear-impulse drift vs truth | 0.0142 | 0.0243 | 0.0666 | 0.0943 | 0.185 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 2.15e-09 | 6.74e-09 | 1.37e-08 | 1.68e-08 | 2.29e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.279 | 0.582 | 0.824 | 1.09 | 1.67 |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.385 | 0.757 | 1.08 | 1.43 | 2.23 |
| ring centroid \|Δz\|  [length] | 0.351 | 0.68 | 0.965 | 1.35 | 2.23 |
| ring radius \|ΔR\|  [length] | 0.0837 | 0.109 | 0.119 | 0.116 | 0.166 |
| core-thickness ratio pred/true | 1.97 | 3.61 | 5.04 | 6.5 | 10.7 |
| core thickness, prediction  [length] | 0.177 | 0.32 | 0.438 | 0.558 | 0.841 |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0951 | 0.165 | 0.224 | 0.285 | 0.478 |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.083 | 0.147 | 0.207 | 0.241 | 0.354 |
| rollout grid velocity relL2 | 0.818 | 0.971 | 0.956 | 0.977 | 1.1 |
| rollout grid vorticity relL2 | 4.75 | 1.67 | 2.31 | 1.53 | 18.6 |
| centred linear-impulse drift vs truth | 0.165 | 0.274 | 0.343 | 0.393 | 0.536 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 5.48e-09 | 5.73e-09 | 1.49e-08 | 1.51e-08 | 1.93e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.026 [1.04] | 0.167 [4.18] | 0.300 [8.80] | 0.94 | 2.49 | 6.34 | 0.132 | 0.562 | 0.778 |
| leapfrog_N160_d2p000_g0p500 | val | 0.077 [0.77] | 0.410 [2.37] | 0.757 [4.81] | 0.85 | 1.23 | 6.51 | 0.802 | 1.048 | 1.055 |
| leapfrog_N320_d0p750_g1p000 | val | 0.026 [1.33] | 0.177 [4.91] | 0.693 [10.22] | 0.98 | 3.17 | 10.33 | 0.115 | 0.519 | 1.084 |
| leapfrog_N640_d0p750_g1p000 | val | 0.025 [1.33] | 0.171 [4.91] | 0.712 [10.21] | 0.98 | 3.10 | 12.05 | 0.148 | 0.638 | 1.392 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.034 [0.71] | 0.112 [3.91] | 0.589 [8.68] | 0.88 | 1.71 | 5.82 | 0.178 | 0.606 | 0.982 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.027 [0.93] | 0.064 [4.00] | 0.436 [8.78] | 0.86 | 1.23 | 5.28 | 0.148 | 0.433 | 0.955 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.729 [1.09] | 2.213 [3.39] | 4.531 [6.88] | 3.85 | 11.18 | 23.92 | 0.959 | 1.041 | 1.071 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.091 [0.72] | 0.421 [1.62] | 0.754 [3.34] | 1.09 | 2.16 | 6.35 | 0.878 | 1.115 | 1.321 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.233 [0.53] | 0.539 [1.89] | 1.212 [3.94] | 1.95 | 5.59 | 11.28 | 0.947 | 1.071 | 1.029 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.023 [1.35] | 0.251 [4.59] | 0.579 [9.40] | 0.88 | 1.57 | 11.08 | 0.095 | 0.597 | 0.991 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.064 [0.23] | 0.125 [0.78] | 0.200 [1.64] | 0.97 | 1.23 | 1.21 | 0.489 | 0.596 | 0.995 |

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
