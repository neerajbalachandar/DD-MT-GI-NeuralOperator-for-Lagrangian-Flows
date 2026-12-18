# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/ablation_seed2_ft/best_model.pt` (epoch 6), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 0.06064 | 0.04755 | 0.3482 |
| TF grid vorticity relL2 | 0.08172 | 0.04239 | 0.6706 |
| TF velocity error share: vortex region | 0.04735 | 0.03616 | 0.2898 |
| TF velocity error share: far field | 0.03648 | 0.03063 | 0.1821 |
| TF particle velocity relL2 | 0.0291 | 0.02653 | 0.2012 |
| TF particle velocity-gradient relL2 | 0.03693 | 0.02607 | 0.2034 |
| TF particle circulation-rate relL2 | 0.05704 | 0.06403 | 0.5366 |
| rollout steps completed | 180 | 180 | 180 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0357 | 0.13 | 0.184 | 0.25 | 0.47 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0949 | 0.194 | 0.374 | 0.451 | 0.822 |
| ring centroid \|Δz\|  [length] | 0.0364 | 0.108 | 0.279 | 0.27 | 0.612 |
| ring radius \|ΔR\|  [length] | 0.0117 | 0.0731 | 0.169 | 0.204 | 0.229 |
| core-thickness ratio pred/true | 0.916 | 1.19 | 2.43 | 3.62 | 9.52 |
| core thickness, prediction  [length] | 0.0616 | 0.0796 | 0.157 | 0.225 | 0.529 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0121 | 0.0421 | 0.089 | 0.135 | 0.25 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0165 | 0.121 | 0.138 | 0.157 | 0.276 |
| rollout grid velocity relL2 | 0.265 | 0.615 | 0.633 | 0.746 | 0.974 |
| rollout grid vorticity relL2 | 0.604 | 2.28 | 6.8 | 10.3 | 43.8 |
| centred linear-impulse drift vs truth | 0.0226 | 0.0499 | 0.12 | 0.222 | 0.398 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 5.8e-09 | 6.47e-09 | 5.44e-09 | 6.96e-09 | 1.9e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0344 | 0.153 | 0.117 | 0.257 | 0.551 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0987 | 0.21 | 0.185 | 0.332 | 0.933 |
| ring centroid \|Δz\|  [length] | 0.036 | 0.178 | 0.097 | 0.22 | 0.66 |
| ring radius \|ΔR\|  [length] | 0.0192 | 0.0259 | 0.062 | 0.0784 | 0.106 |
| core-thickness ratio pred/true | 0.839 | 0.775 | 1.58 | 2.67 | 11 |
| core thickness, prediction  [length] | 0.058 | 0.054 | 0.0979 | 0.164 | 0.534 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.00883 | 0.019 | 0.0615 | 0.115 | 0.39 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.00928 | 0.026 | 0.0972 | 0.16 | 0.372 |
| rollout grid velocity relL2 | 0.211 | 0.478 | 0.606 | 0.631 | 0.879 |
| rollout grid vorticity relL2 | 0.482 | 2.13 | 1.4 | 0.994 | 1.18 |
| centred linear-impulse drift vs truth | 0.0125 | 0.034 | 0.0714 | 0.0918 | 0.271 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 2.59e-09 | 8.98e-09 | 1.14e-08 | 8.88e-09 | 1.69e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.274 | 0.599 | 0.839 | 1.06 | 1.59 |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.386 | 0.773 | 1.08 | 1.39 | 2.09 |
| ring centroid \|Δz\|  [length] | 0.375 | 0.789 | 1.11 | 1.44 | 2.13 |
| ring radius \|ΔR\|  [length] | 0.0452 | 0.0843 | 0.0904 | 0.105 | 0.196 |
| core-thickness ratio pred/true | 1.74 | 3.04 | 4.48 | 6.09 | 9.8 |
| core thickness, prediction  [length] | 0.145 | 0.243 | 0.346 | 0.454 | 0.666 |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0747 | 0.143 | 0.215 | 0.293 | 0.368 |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.0667 | 0.0898 | 0.12 | 0.158 | 0.235 |
| rollout grid velocity relL2 | 0.756 | 0.944 | 0.912 | 0.91 | 0.955 |
| rollout grid vorticity relL2 | 5.95 | 1.52 | 2.24 | 1.6 | 16.2 |
| centred linear-impulse drift vs truth | 0.182 | 0.313 | 0.31 | 0.361 | 0.413 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 5.38e-09 | 1.66e-08 | 2.21e-08 | 2.3e-08 | 2.14e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.028 [1.04] | 0.155 [4.18] | 0.363 [8.80] | 0.88 | 2.74 | 8.55 | 0.150 | 0.613 | 0.831 |
| leapfrog_N160_d2p000_g0p500 | val | 0.063 [0.77] | 0.296 [2.37] | 0.663 [4.81] | 0.90 | 1.43 | 5.93 | 0.642 | 0.644 | 1.092 |
| leapfrog_N320_d0p750_g1p000 | val | 0.026 [1.33] | 0.146 [4.91] | 0.404 [10.22] | 0.94 | 2.76 | 9.86 | 0.120 | 0.552 | 0.949 |
| leapfrog_N640_d0p750_g1p000 | val | 0.025 [1.33] | 0.137 [4.91] | 0.450 [10.21] | 0.94 | 2.78 | 13.76 | 0.148 | 0.723 | 1.025 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.037 [0.71] | 0.167 [3.91] | 0.670 [8.68] | 0.82 | 1.82 | 12.22 | 0.198 | 0.768 | 0.876 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.031 [0.93] | 0.067 [4.00] | 0.432 [8.78] | 0.86 | 1.34 | 9.72 | 0.223 | 0.444 | 0.882 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.742 [1.09] | 2.263 [3.39] | 4.685 [6.88] | 3.76 | 11.84 | 25.41 | 0.967 | 1.048 | 1.069 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.074 [0.72] | 0.255 [1.62] | 0.246 [3.34] | 1.12 | 2.01 | 6.84 | 0.683 | 0.953 | 0.775 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.213 [0.53] | 0.715 [1.89] | 1.236 [3.94] | 1.10 | 2.79 | 5.39 | 0.876 | 1.064 | 1.062 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.026 [1.35] | 0.230 [4.59] | 0.301 [9.40] | 0.88 | 1.54 | 5.11 | 0.123 | 0.628 | 0.886 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.066 [0.23] | 0.122 [0.78] | 0.178 [1.64] | 0.98 | 1.29 | 1.57 | 0.497 | 0.584 | 0.915 |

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
