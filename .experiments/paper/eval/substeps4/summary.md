# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/runs/vortex_gino_full/best_model.pt` (epoch 80), integrator rk4 with 4 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 0.05691 | 0.04674 | 0.3434 |
| TF grid vorticity relL2 | 0.07703 | 0.04445 | 0.6063 |
| TF velocity error share: vortex region | 0.04172 | 0.03348 | 0.2481 |
| TF velocity error share: far field | 0.03747 | 0.03228 | 0.2316 |
| TF particle velocity relL2 | 0.02713 | 0.02312 | 0.2083 |
| TF particle velocity-gradient relL2 | 0.03911 | 0.02694 | 0.2011 |
| TF particle circulation-rate relL2 | 0.05917 | 0.06256 | 0.5769 |
| rollout steps completed | 180 | 180 | 180 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0316 | 0.0727 | 0.148 | 0.267 | 0.834 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0914 | 0.147 | 0.286 | 0.517 | 1.36 |
| ring centroid \|Δz\|  [length] | 0.0267 | 0.0533 | 0.159 | 0.201 | 0.211 |
| ring radius \|ΔR\|  [length] | 0.00946 | 0.02 | 0.0733 | 0.199 | 0.606 |
| core-thickness ratio pred/true | 1.1 | 1.57 | 3.22 | 5.92 | 23.8 |
| core thickness, prediction  [length] | 0.0735 | 0.106 | 0.211 | 0.374 | 1.3 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0125 | 0.0493 | 0.124 | 0.262 | 1 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0128 | 0.0633 | 0.158 | 0.334 | 0.71 |
| rollout grid velocity relL2 | 0.189 | 0.43 | 0.567 | 0.882 | 1.05 |
| rollout grid vorticity relL2 | 0.375 | 2.43 | 6.41 | 5.56 | 20.9 |
| centred linear-impulse drift vs truth | 0.0112 | 0.021 | 0.092 | 0.227 | 0.643 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00252 | 0.0031 | 0.0435 | 0.117 | 0.114 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0288 | 0.0418 | 0.111 | 0.285 | 0.714 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.107 | 0.117 | 0.203 | 0.446 | 1.31 |
| ring centroid \|Δz\|  [length] | 0.0166 | 0.0325 | 0.0847 | 0.136 | 0.483 |
| ring radius \|ΔR\|  [length] | 0.00905 | 0.00509 | 0.0111 | 0.0532 | 0.166 |
| core-thickness ratio pred/true | 1.14 | 1.4 | 2.22 | 3.66 | 14.3 |
| core thickness, prediction  [length] | 0.0786 | 0.0954 | 0.136 | 0.22 | 0.727 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.00852 | 0.0236 | 0.067 | 0.135 | 0.466 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.0102 | 0.0509 | 0.195 | 0.517 | 1.06 |
| rollout grid velocity relL2 | 0.0979 | 0.22 | 0.579 | 0.893 | 1.09 |
| rollout grid vorticity relL2 | 0.261 | 0.486 | 0.781 | 1.46 | 1.14 |
| centred linear-impulse drift vs truth | 0.00524 | 0.0242 | 0.0672 | 0.155 | 0.372 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00376 | 0.0164 | 0.0348 | 0.0768 | 0.0962 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.244 | 0.554 | 0.877 | 1.16 | 1.79 |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.353 | 0.72 | 1.11 | 1.48 | 2.31 |
| ring centroid \|Δz\|  [length] | 0.309 | 0.577 | 0.831 | 1.13 | 1.99 |
| ring radius \|ΔR\|  [length] | 0.0356 | 0.0766 | 0.0683 | 0.184 | 0.315 |
| core-thickness ratio pred/true | 1.97 | 3.88 | 5.84 | 7.74 | 11.1 |
| core thickness, prediction  [length] | 0.177 | 0.358 | 0.566 | 0.765 | 1.03 |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0969 | 0.22 | 0.354 | 0.462 | 0.632 |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.0956 | 0.27 | 0.366 | 0.39 | 0.491 |
| rollout grid velocity relL2 | 0.708 | 0.819 | 0.895 | 0.872 | 1.03 |
| rollout grid vorticity relL2 | 4.01 | 1.8 | 1.76 | 1.65 | 12.8 |
| centred linear-impulse drift vs truth | 0.178 | 0.256 | 0.351 | 0.397 | 0.477 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.0595 | 0.0878 | 0.0582 | 0.061 | 0.0636 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.025 [1.04] | 0.116 [4.18] | 0.389 [8.80] | 1.04 | 3.15 | 10.16 | 0.102 | 0.487 | 0.906 |
| leapfrog_N160_d2p000_g0p500 | val | 0.048 [0.77] | 0.133 [2.37] | 0.482 [4.81] | 1.15 | 1.74 | 5.54 | 0.429 | 0.508 | 1.085 |
| leapfrog_N320_d0p750_g1p000 | val | 0.027 [1.33] | 0.177 [4.91] | 1.248 [10.22] | 1.09 | 4.03 | 38.73 | 0.110 | 0.590 | 1.162 |
| leapfrog_N640_d0p750_g1p000 | val | 0.026 [1.33] | 0.165 [4.91] | 1.216 [10.21] | 1.09 | 3.94 | 40.92 | 0.114 | 0.683 | 1.036 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.030 [0.71] | 0.126 [3.91] | 0.889 [8.68] | 1.13 | 2.30 | 13.43 | 0.101 | 0.597 | 1.082 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.027 [0.93] | 0.096 [4.00] | 0.538 [8.78] | 1.15 | 2.15 | 15.20 | 0.095 | 0.562 | 1.089 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.698 [1.09] | 2.460 [3.39] | 5.098 [6.88] | 3.67 | 10.51 | 18.47 | 1.077 | 1.063 | 1.067 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.053 [0.72] | 0.175 [1.62] | 0.492 [3.34] | 1.29 | 2.15 | 6.16 | 0.420 | 0.921 | 1.176 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.157 [0.53] | 0.766 [1.89] | 1.446 [3.94] | 1.88 | 9.34 | 18.75 | 0.823 | 1.067 | 0.977 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.029 [1.35] | 0.083 [4.59] | 0.536 [9.40] | 1.07 | 1.80 | 17.23 | 0.115 | 0.459 | 1.038 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.070 [0.23] | 0.107 [0.78] | 0.142 [1.64] | 1.05 | 1.35 | 1.05 | 0.511 | 0.527 | 0.890 |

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
