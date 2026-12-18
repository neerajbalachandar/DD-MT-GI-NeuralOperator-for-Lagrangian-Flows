# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/ablation_mean_encoder_ft/best_model.pt` (epoch 14), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 0.1976 | 0.07482 | 0.4972 |
| TF grid vorticity relL2 | 0.09833 | 0.05407 | 0.6673 |
| TF velocity error share: vortex region | 0.1613 | 0.05524 | 0.3887 |
| TF velocity error share: far field | 0.109 | 0.05025 | 0.3057 |
| TF particle velocity relL2 | 0.1152 | 0.03766 | 0.3 |
| TF particle velocity-gradient relL2 | 0.05218 | 0.03139 | 0.2533 |
| TF particle circulation-rate relL2 | 0.1181 | 0.07125 | 0.6054 |
| rollout steps completed | 180 | 180 | 168.5 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.168 | 0.404 | 0.596 | 0.865 | 1.47 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.278 | 0.574 | 0.856 | 1.19 | 2.08 |
| ring centroid \|Δz\|  [length] | 0.229 | 0.535 | 0.794 | 1.1 | 1.99 |
| ring radius \|ΔR\|  [length] | 0.0925 | 0.0988 | 0.154 | 0.147 | 0.169 |
| core-thickness ratio pred/true | 1.09 | 1.56 | 2.98 | 4.12 | 10.3 |
| core thickness, prediction  [length] | 0.0735 | 0.107 | 0.191 | 0.262 | 0.566 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0208 | 0.0539 | 0.118 | 0.143 | 0.294 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0255 | 0.076 | 0.121 | 0.19 | 0.259 |
| rollout grid velocity relL2 | 0.65 | 0.843 | 0.934 | 1.08 | 1.2 |
| rollout grid vorticity relL2 | 1.17 | 2.62 | 4.57 | 6.7 | 91.7 |
| centred linear-impulse drift vs truth | 0.0336 | 0.0598 | 0.0943 | 0.144 | 0.249 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 2.91e-09 | 4.37e-09 | 4.12e-09 | 5.98e-09 | 1.59e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.063 | 0.239 | 0.143 | 0.199 | 0.496 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.125 | 0.331 | 0.213 | 0.282 | 0.927 |
| ring centroid \|Δz\|  [length] | 0.0747 | 0.29 | 0.138 | 0.185 | 0.698 |
| ring radius \|ΔR\|  [length] | 0.0518 | 0.0641 | 0.0773 | 0.0526 | 0.204 |
| core-thickness ratio pred/true | 0.962 | 1.02 | 1.59 | 2.48 | 9.63 |
| core thickness, prediction  [length] | 0.0661 | 0.0694 | 0.096 | 0.148 | 0.488 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.0116 | 0.0195 | 0.0464 | 0.0919 | 0.306 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.0174 | 0.0316 | 0.0608 | 0.0831 | 0.186 |
| rollout grid velocity relL2 | 0.388 | 0.601 | 0.58 | 0.653 | 0.896 |
| rollout grid vorticity relL2 | 0.949 | 1.52 | 1.05 | 1.16 | 1.14 |
| centred linear-impulse drift vs truth | 0.00912 | 0.0178 | 0.0515 | 0.0772 | 0.156 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 1.31e-09 | 4.71e-09 | 5.38e-09 | 3.52e-09 | 5.55e-09 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.336 | 0.694 | 0.944 | 1.16 | 2.1 (n=2/4) |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.454 | 0.899 | 1.27 | 1.64 | 3.21 (n=2/4) |
| ring centroid \|Δz\|  [length] | 0.456 | 0.924 | 1.33 | 1.76 | 3.01 (n=2/4) |
| ring radius \|ΔR\|  [length] | 0.0539 | 0.0414 | 0.0242 | 0.0232 | 0.132 (n=2/4) |
| core-thickness ratio pred/true | 1.82 | 3.72 | 5.41 | 7.14 | 14.3 (n=2/4) |
| core thickness, prediction  [length] | 0.164 | 0.308 | 0.43 | 0.549 | 0.779 (n=2/4) |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0857 | 0.161 | 0.217 | 0.27 | 0.391 (n=2/4) |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.0771 | 0.149 | 0.193 | 0.257 | 0.235 (n=2/4) |
| rollout grid velocity relL2 | 0.844 | 0.903 | 0.888 | 0.872 | 1.02 (n=2/4) |
| rollout grid vorticity relL2 | 5.27 | 1.88 | 1.54 | 1.71 | 10.8 (n=2/4) |
| centred linear-impulse drift vs truth | 0.192 | 0.291 | 0.298 | 0.291 | 0.466 (n=2/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 6.78e-09 | 9.53e-09 | 1.13e-08 | 1.16e-08 | 1.28e-08 (n=2/4) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.50 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.065 [1.04] | 0.290 [4.18] | 0.659 [8.80] | 1.00 | 2.70 | 8.01 | 0.497 | 0.820 | 1.008 |
| leapfrog_N160_d2p000_g0p500 | val | 0.186 [0.77] | 0.616 [2.37] | 1.219 [4.81] | 1.17 | 2.01 | 4.36 | 0.983 | 1.199 | 1.231 |
| leapfrog_N320_d0p750_g1p000 | val | 0.074 [1.33] | 0.273 [4.91] | 0.886 [10.22] | 1.00 | 2.68 | 12.12 | 0.322 | 0.649 | 1.087 |
| leapfrog_N640_d0p750_g1p000 | val | 0.347 [1.33] | 1.204 [4.91] | 3.123 [10.21] | 1.21 | 4.54 | 16.55 | 0.797 | 1.066 | 1.473 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.083 [0.71] | 0.239 [3.91] | 0.515 [8.68] | 0.98 | 2.03 | 11.11 | 0.438 | 0.763 | 0.858 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.043 [0.93] | 0.048 [4.00] | 0.477 [8.78] | 0.94 | 1.16 | 8.15 | 0.337 | 0.397 | 0.934 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.809 [1.09] | 2.276 [3.39] | 4.073 [6.88] | 3.15 | 13.13 | 26.95 | 1.088 | 1.132 | 1.343 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.101 [0.72] | 0.218 [1.62] | - [3.34] | 1.34 | 3.15 | - | 0.873 | 0.948 | - |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.371 [0.53] | 1.200 [1.89] | - [3.94] | 1.79 | 4.02 | - | 0.928 | 1.029 | - |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.025 [1.35] | 0.061 [4.59] | 0.396 [9.40] | 0.94 | 1.33 | 7.67 | 0.100 | 0.360 | 0.953 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.061 [0.23] | 0.082 [0.78] | 0.129 [1.64] | 0.99 | 1.34 | 1.74 | 0.487 | 0.443 | 0.694 |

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
