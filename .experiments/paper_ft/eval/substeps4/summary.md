# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/vortex_gino_finetune/best_model.pt` (epoch 13), integrator rk4 with 4 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 0.05863 | 0.04772 | 0.3382 |
| TF grid vorticity relL2 | 0.08608 | 0.04208 | 0.665 |
| TF velocity error share: vortex region | 0.04545 | 0.03685 | 0.2836 |
| TF velocity error share: far field | 0.03566 | 0.03002 | 0.1738 |
| TF particle velocity relL2 | 0.02703 | 0.02339 | 0.1969 |
| TF particle velocity-gradient relL2 | 0.03792 | 0.026 | 0.2146 |
| TF particle circulation-rate relL2 | 0.05445 | 0.05902 | 0.504 |
| rollout steps completed | 180 | 180 | 180 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.03 | 0.0771 | 0.16 | 0.191 | 0.261 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0769 | 0.146 | 0.279 | 0.354 | 0.486 |
| ring centroid \|Δz\|  [length] | 0.0254 | 0.0725 | 0.184 | 0.224 | 0.216 |
| ring radius \|ΔR\|  [length] | 0.0121 | 0.0419 | 0.0867 | 0.12 | 0.179 |
| core-thickness ratio pred/true | 1 | 1.23 | 2.39 | 2.9 | 5.7 |
| core thickness, prediction  [length] | 0.0674 | 0.0829 | 0.155 | 0.184 | 0.315 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.00955 | 0.0301 | 0.0888 | 0.0917 | 0.13 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.00868 | 0.0469 | 0.131 | 0.101 | 0.336 |
| rollout grid velocity relL2 | 0.195 | 0.436 | 0.581 | 0.726 | 0.799 |
| rollout grid vorticity relL2 | 0.385 | 1.12 | 4.86 | 2.79 | 3.87 |
| centred linear-impulse drift vs truth | 0.0203 | 0.0341 | 0.064 | 0.103 | 0.228 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 3.25e-09 | 4.11e-09 | 5.49e-09 | 8.48e-09 | 1.28e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0259 | 0.053 | 0.04 | 0.0848 | 0.409 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0769 | 0.122 | 0.101 | 0.153 | 0.624 |
| ring centroid \|Δz\|  [length] | 0.0179 | 0.0657 | 0.0291 | 0.0811 | 0.502 |
| ring radius \|ΔR\|  [length] | 0.0115 | 0.00819 | 0.0252 | 0.0407 | 0.0222 |
| core-thickness ratio pred/true | 0.99 | 1.02 | 1.18 | 1.3 | 4.01 |
| core thickness, prediction  [length] | 0.0684 | 0.0714 | 0.0738 | 0.0791 | 0.205 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.00732 | 0.0115 | 0.0239 | 0.0312 | 0.145 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.00604 | 0.0255 | 0.0294 | 0.0694 | 0.144 |
| rollout grid velocity relL2 | 0.108 | 0.24 | 0.259 | 0.491 | 0.909 |
| rollout grid vorticity relL2 | 0.176 | 0.642 | 0.389 | 0.954 | 0.978 |
| centred linear-impulse drift vs truth | 0.00886 | 0.0158 | 0.0233 | 0.0324 | 0.0869 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 1.75e-09 | 5.61e-09 | 5.3e-09 | 6.34e-09 | 9.27e-09 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.255 | 0.542 | 0.797 | 1.01 | 1.38 |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.363 | 0.699 | 1.01 | 1.31 | 1.87 |
| ring centroid \|Δz\|  [length] | 0.332 | 0.611 | 0.859 | 1.14 | 1.74 |
| ring radius \|ΔR\|  [length] | 0.049 | 0.0977 | 0.149 | 0.185 | 0.227 |
| core-thickness ratio pred/true | 2.05 | 3.36 | 4.68 | 5.83 | 8.83 |
| core thickness, prediction  [length] | 0.175 | 0.268 | 0.354 | 0.434 | 0.663 |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0975 | 0.155 | 0.206 | 0.243 | 0.293 |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.129 | 0.271 | 0.404 | 0.475 | 0.425 |
| rollout grid velocity relL2 | 0.742 | 0.915 | 0.905 | 0.925 | 1.04 |
| rollout grid vorticity relL2 | 4.34 | 1.96 | 2.24 | 1.34 | 6.73 |
| centred linear-impulse drift vs truth | 0.292 | 0.356 | 0.347 | 0.366 | 0.383 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 6.41e-09 | 1.4e-08 | 2.17e-08 | 1.98e-08 | 2.47e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.024 [1.04] | 0.169 [4.18] | 0.249 [8.80] | 0.99 | 2.01 | 3.42 | 0.101 | 0.567 | 0.893 |
| leapfrog_N160_d2p000_g0p500 | val | 0.052 [0.77] | 0.208 [2.37] | 0.320 [4.81] | 1.02 | 1.41 | 2.05 | 0.512 | 0.699 | 0.934 |
| leapfrog_N320_d0p750_g1p000 | val | 0.023 [1.33] | 0.133 [4.91] | 0.238 [10.22] | 1.01 | 3.07 | 8.23 | 0.079 | 0.433 | 0.755 |
| leapfrog_N640_d0p750_g1p000 | val | 0.022 [1.33] | 0.131 [4.91] | 0.239 [10.21] | 1.01 | 3.05 | 9.11 | 0.088 | 0.625 | 0.612 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.029 [0.71] | 0.042 [3.91] | 0.468 [8.68] | 0.98 | 1.12 | 2.04 | 0.129 | 0.259 | 0.963 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.023 [0.93] | 0.038 [4.00] | 0.351 [8.78] | 1.00 | 1.24 | 5.98 | 0.086 | 0.259 | 0.855 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.699 [1.09] | 2.173 [3.39] | 4.377 [6.88] | 4.46 | 13.16 | 23.38 | 1.039 | 1.044 | 1.057 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.059 [0.72] | 0.270 [1.62] | 0.314 [3.34] | 1.16 | 1.83 | 2.96 | 0.570 | 0.959 | 1.068 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.197 [0.53] | 0.640 [1.89] | 0.677 [3.94] | 1.60 | 2.57 | 8.13 | 0.861 | 1.081 | 1.064 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.022 [1.35] | 0.048 [4.59] | 0.266 [9.40] | 0.94 | 1.09 | 6.46 | 0.073 | 0.266 | 0.935 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.065 [0.23] | 0.107 [0.78] | 0.165 [1.64] | 0.96 | 1.16 | 0.86 | 0.499 | 0.537 | 0.974 |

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
