# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/vortex_gino_full/best_model.pt` (epoch 80), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 0.05691 | 0.04674 | 0.3434 |
| TF grid vorticity relL2 | 0.08946 | 0.04439 | 0.6382 |
| TF velocity error share: vortex region | 0.04406 | 0.03625 | 0.2885 |
| TF velocity error share: far field | 0.03476 | 0.02919 | 0.1749 |
| TF particle velocity relL2 | 0.02713 | 0.02311 | 0.2083 |
| TF particle velocity-gradient relL2 | 0.03911 | 0.02694 | 0.2011 |
| TF particle circulation-rate relL2 | 0.05917 | 0.06256 | 0.5769 |
| rollout steps completed | 180 | 180 | 180 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0313 | 0.0735 | 0.161 | 0.297 | 0.793 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0852 | 0.147 | 0.3 | 0.555 | 1.31 |
| ring centroid \|Δz\|  [length] | 0.0273 | 0.0561 | 0.15 | 0.245 | 0.353 |
| ring radius \|ΔR\|  [length] | 0.00896 | 0.0174 | 0.089 | 0.203 | 0.557 |
| core-thickness ratio pred/true | 1.07 | 1.5 | 3.27 | 6.36 | 23.5 |
| core thickness, prediction  [length] | 0.0721 | 0.101 | 0.216 | 0.402 | 1.27 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.012 | 0.0468 | 0.129 | 0.276 | 0.954 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0128 | 0.0701 | 0.174 | 0.395 | 0.749 |
| rollout grid velocity relL2 | 0.189 | 0.438 | 0.584 | 0.921 | 1.01 |
| rollout grid vorticity relL2 | 0.387 | 2.44 | 9.6 | 5.39 | 19.3 |
| centred linear-impulse drift vs truth | 0.0112 | 0.0215 | 0.102 | 0.25 | 0.665 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00251 | 0.00431 | 0.0464 | 0.133 | 0.148 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0284 | 0.0412 | 0.0995 | 0.238 | 0.632 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.105 | 0.113 | 0.186 | 0.381 | 1.15 |
| ring centroid \|Δz\|  [length] | 0.0157 | 0.0284 | 0.0565 | 0.119 | 0.462 |
| ring radius \|ΔR\|  [length] | 0.00894 | 0.0061 | 0.0155 | 0.0711 | 0.243 |
| core-thickness ratio pred/true | 1.12 | 1.33 | 2.07 | 3.13 | 14.2 |
| core thickness, prediction  [length] | 0.0772 | 0.0915 | 0.127 | 0.188 | 0.728 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.00832 | 0.0228 | 0.0625 | 0.117 | 0.49 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.0102 | 0.0505 | 0.185 | 0.456 | 0.915 |
| rollout grid velocity relL2 | 0.0955 | 0.213 | 0.541 | 0.854 | 1.06 |
| rollout grid vorticity relL2 | 0.257 | 0.446 | 0.75 | 1.45 | 1.19 |
| centred linear-impulse drift vs truth | 0.0057 | 0.0247 | 0.064 | 0.144 | 0.45 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00371 | 0.0166 | 0.0362 | 0.0811 | 0.152 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.244 | 0.543 | 0.853 | 1.12 | 1.72 |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.352 | 0.708 | 1.09 | 1.45 | 2.26 |
| ring centroid \|Δz\|  [length] | 0.306 | 0.568 | 0.822 | 1.11 | 1.91 |
| ring radius \|ΔR\|  [length] | 0.0368 | 0.0858 | 0.062 | 0.146 | 0.28 |
| core-thickness ratio pred/true | 1.95 | 3.75 | 5.7 | 7.63 | 11.3 |
| core thickness, prediction  [length] | 0.175 | 0.344 | 0.547 | 0.741 | 1.04 |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0965 | 0.209 | 0.348 | 0.468 | 0.633 |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.0993 | 0.276 | 0.377 | 0.389 | 0.479 |
| rollout grid velocity relL2 | 0.708 | 0.818 | 0.896 | 0.864 | 1.02 |
| rollout grid vorticity relL2 | 4.06 | 1.86 | 1.7 | 1.69 | 24.7 |
| centred linear-impulse drift vs truth | 0.193 | 0.273 | 0.371 | 0.419 | 0.507 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.0543 | 0.0843 | 0.052 | 0.0549 | 0.0585 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.025 [1.04] | 0.113 [4.18] | 0.377 [8.80] | 1.03 | 3.09 | 11.21 | 0.101 | 0.485 | 0.970 |
| leapfrog_N160_d2p000_g0p500 | val | 0.048 [0.77] | 0.133 [2.37] | 0.586 [4.81] | 1.14 | 1.65 | 6.22 | 0.431 | 0.511 | 1.096 |
| leapfrog_N320_d0p750_g1p000 | val | 0.027 [1.33] | 0.203 [4.91] | 1.163 [10.22] | 1.06 | 4.19 | 40.68 | 0.110 | 0.624 | 1.021 |
| leapfrog_N640_d0p750_g1p000 | val | 0.025 [1.33] | 0.194 [4.91] | 1.045 [10.21] | 1.06 | 4.14 | 35.89 | 0.114 | 0.716 | 0.963 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.030 [0.71] | 0.117 [3.91] | 0.750 [8.68] | 1.11 | 2.16 | 12.80 | 0.100 | 0.563 | 1.001 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.027 [0.93] | 0.082 [4.00] | 0.513 [8.78] | 1.13 | 1.98 | 15.62 | 0.091 | 0.518 | 1.111 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.696 [1.09] | 2.396 [3.39] | 4.925 [6.88] | 3.57 | 10.55 | 19.72 | 1.075 | 1.063 | 1.087 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.053 [0.72] | 0.177 [1.62] | 0.445 [3.34] | 1.28 | 2.10 | 5.60 | 0.421 | 0.923 | 1.106 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.156 [0.53] | 0.733 [1.89] | 1.360 [3.94] | 1.87 | 8.83 | 18.74 | 0.826 | 1.072 | 0.987 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.029 [1.35] | 0.094 [4.59] | 0.513 [9.40] | 1.04 | 1.66 | 19.09 | 0.115 | 0.504 | 0.965 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.070 [0.23] | 0.107 [0.78] | 0.141 [1.64] | 1.05 | 1.35 | 1.05 | 0.511 | 0.526 | 0.887 |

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
