# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/vortex_gino_finetune/best_model.pt` (epoch 13), integrator rk4 with 1 substeps per saved interval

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
| set distance / R0 | 0.0438 | 0.0933 | 0.128 | 0.216 | 0.398 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.093 | 0.138 | 0.179 | 0.317 | 0.618 |
| ring centroid \|Δz\|  [length] | 0.0412 | 0.105 | 0.101 | 0.179 | 0.329 |
| ring radius \|ΔR\|  [length] | 0.00986 | 0.0187 | 0.0541 | 0.121 | 0.179 |
| core-thickness ratio pred/true | 0.624 | 0.67 | 1.07 | 2.34 | 3.66 |
| core thickness, prediction  [length] | 0.0423 | 0.0441 | 0.0686 | 0.15 | 0.207 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.00958 | 0.0259 | 0.0451 | 0.102 | 0.131 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.00774 | 0.0395 | 0.0818 | 0.147 | 0.508 |
| rollout grid velocity relL2 | 0.292 | 0.487 | 0.529 | 0.744 | 1.01 |
| rollout grid vorticity relL2 | 0.784 | 0.788 | 1.27 | 4.82 | 52.7 |
| centred linear-impulse drift vs truth | 0.0225 | 0.0333 | 0.0759 | 0.142 | 0.287 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 5.77e-09 | 8.36e-09 | 9.68e-09 | 9.06e-09 | 1.48e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0407 | 0.13 | 0.0938 | 0.277 | 0.428 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0776 | 0.178 | 0.143 | 0.329 | 0.793 |
| ring centroid \|Δz\|  [length] | 0.0265 | 0.147 | 0.0624 | 0.262 | 0.649 |
| ring radius \|ΔR\|  [length] | 0.0237 | 0.026 | 0.0803 | 0.147 | 0.249 |
| core-thickness ratio pred/true | 0.388 | 0.582 | 0.81 | 1.27 | 4.46 |
| core thickness, prediction  [length] | 0.027 | 0.0401 | 0.0494 | 0.0787 | 0.226 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.0104 | 0.0245 | 0.0318 | 0.0564 | 0.163 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.00793 | 0.0525 | 0.0885 | 0.0627 | 0.252 |
| rollout grid velocity relL2 | 0.227 | 0.487 | 0.53 | 0.841 | 0.936 |
| rollout grid vorticity relL2 | 0.9 | 2.29 | 1.27 | 1.6 | 1.05 |
| centred linear-impulse drift vs truth | 0.0155 | 0.0247 | 0.0688 | 0.107 | 0.206 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 5.39e-09 | 9.87e-09 | 1.1e-08 | 9.66e-09 | 1.44e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.256 | 0.55 | 0.814 | 1.06 | 1.56 |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.355 | 0.688 | 1 | 1.31 | 1.9 |
| ring centroid \|Δz\|  [length] | 0.327 | 0.619 | 0.921 | 1.24 | 1.86 |
| ring radius \|ΔR\|  [length] | 0.0558 | 0.0987 | 0.123 | 0.141 | 0.209 |
| core-thickness ratio pred/true | 1.7 | 2.82 | 3.53 | 4.2 | 6.33 |
| core thickness, prediction  [length] | 0.152 | 0.227 | 0.267 | 0.311 | 0.466 |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0874 | 0.139 | 0.156 | 0.164 | 0.202 |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.107 | 0.248 | 0.35 | 0.419 | 0.414 |
| rollout grid velocity relL2 | 0.805 | 0.931 | 0.947 | 0.974 | 1.12 |
| rollout grid vorticity relL2 | 5.76 | 1.54 | 2.9 | 2.59 | 12.9 |
| centred linear-impulse drift vs truth | 0.269 | 0.321 | 0.349 | 0.359 | 0.504 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 6.61e-09 | 1.33e-08 | 1.51e-08 | 1.77e-08 | 3.21e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.037 [1.04] | 0.106 [4.18] | 0.325 [8.80] | 0.52 | 1.41 | 3.39 | 0.158 | 0.502 | 0.941 |
| leapfrog_N160_d2p000_g0p500 | val | 0.066 [0.77] | 0.247 [2.37] | 0.673 [4.81] | 0.68 | 1.30 | 2.67 | 0.765 | 0.797 | 1.154 |
| leapfrog_N320_d0p750_g1p000 | val | 0.036 [1.33] | 0.080 [4.91] | 0.282 [10.22] | 0.64 | 0.80 | 4.16 | 0.116 | 0.285 | 0.961 |
| leapfrog_N640_d0p750_g1p000 | val | 0.035 [1.33] | 0.078 [4.91] | 0.313 [10.21] | 0.65 | 0.78 | 4.43 | 0.129 | 0.531 | 0.973 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.040 [0.71] | 0.095 [3.91] | 0.546 [8.68] | 0.36 | 0.79 | 2.54 | 0.211 | 0.558 | 0.979 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.041 [0.93] | 0.092 [4.00] | 0.309 [8.78] | 0.42 | 0.83 | 6.37 | 0.242 | 0.502 | 0.893 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.689 [1.09] | 2.183 [3.39] | 4.560 [6.88] | 3.44 | 9.69 | 16.24 | 1.036 | 1.076 | 1.090 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.080 [0.72] | 0.320 [1.62] | 0.520 [3.34] | 0.82 | 1.42 | 2.96 | 0.839 | 1.087 | 1.278 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.190 [0.53] | 0.647 [1.89] | 0.978 [3.94] | 1.57 | 1.85 | 5.29 | 0.848 | 1.090 | 1.123 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.046 [1.35] | 0.221 [4.59] | 0.261 [9.40] | 0.38 | 1.00 | 4.35 | 0.282 | 0.761 | 0.789 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.065 [0.23] | 0.106 [0.78] | 0.164 [1.64] | 0.96 | 1.16 | 0.85 | 0.498 | 0.535 | 0.973 |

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
