# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/vortex_gino_finetune/best_model.pt` (epoch 13), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 0.05863 | 0.04772 | 0.3382 |
| TF grid vorticity relL2 | 0.07942 | 0.04764 | 0.6371 |
| TF velocity error share: vortex region | 0.04321 | 0.03408 | 0.2433 |
| TF velocity error share: far field | 0.03827 | 0.03309 | 0.2299 |
| TF particle velocity relL2 | 0.02703 | 0.02339 | 0.1969 |
| TF particle velocity-gradient relL2 | 0.03792 | 0.026 | 0.2146 |
| TF particle circulation-rate relL2 | 0.05445 | 0.05902 | 0.504 |
| rollout steps completed | 180 | 180 | 161.5 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0304 | 0.0662 | 0.131 | 0.148 | 0.269 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.114 | 0.138 | 0.243 | 0.312 | 0.526 |
| ring centroid \|Δz\|  [length] | 0.0241 | 0.0692 | 0.14 | 0.157 | 0.158 |
| ring radius \|ΔR\|  [length] | 0.00965 | 0.0334 | 0.0629 | 0.123 | 0.178 |
| core-thickness ratio pred/true | 1.13 | 1.43 | 2.78 | 3.35 | 9.59 |
| core thickness, prediction  [length] | 0.0755 | 0.0964 | 0.181 | 0.214 | 0.53 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0101 | 0.0341 | 0.103 | 0.102 | 0.138 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0108 | 0.0395 | 0.0638 | 0.126 | 0.236 |
| rollout grid velocity relL2 | 0.169 | 0.38 | 0.517 | 0.668 | 0.791 |
| rollout grid vorticity relL2 | 0.322 | 2.42 | 4.37 | 5.42 | 10.3 |
| centred linear-impulse drift vs truth | 0.0188 | 0.04 | 0.08 | 0.116 | 0.168 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 4.35e-09 | 4.69e-09 | 5.29e-09 | 5.58e-09 | 1.57e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0328 | 0.0819 | 0.0919 | 0.239 | 0.538 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.124 | 0.159 | 0.173 | 0.325 | 0.855 |
| ring centroid \|Δz\|  [length] | 0.038 | 0.112 | 0.145 | 0.299 | 0.796 |
| ring radius \|ΔR\|  [length] | 0.0117 | 0.00637 | 0.0243 | 0.0531 | 0.102 |
| core-thickness ratio pred/true | 1.11 | 1.21 | 1.41 | 1.5 | 2.54 |
| core thickness, prediction  [length] | 0.0763 | 0.0834 | 0.0865 | 0.0908 | 0.126 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.00645 | 0.0108 | 0.0202 | 0.0231 | 0.0628 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.00442 | 0.0145 | 0.0261 | 0.0485 | 0.172 |
| rollout grid velocity relL2 | 0.151 | 0.337 | 0.579 | 0.759 | 0.851 |
| rollout grid vorticity relL2 | 0.266 | 0.971 | 0.531 | 0.869 | 0.989 |
| centred linear-impulse drift vs truth | 0.00809 | 0.0147 | 0.0235 | 0.0484 | 0.09 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 2.65e-09 | 4.25e-09 | 7.04e-09 | 1.02e-08 | 1.31e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.254 | 0.542 | 0.822 | 0.291 (n=3/4) | 0.292 (n=3/4) |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.363 | 0.697 | 1.04 | 0.494 (n=3/4) | 0.565 (n=3/4) |
| ring centroid \|Δz\|  [length] | 0.333 | 0.625 | 0.925 | 0.38 (n=3/4) | 0.345 (n=3/4) |
| ring radius \|ΔR\|  [length] | 0.0441 | 0.0856 | 0.127 | 0.161 (n=3/4) | 0.177 (n=3/4) |
| core-thickness ratio pred/true | 2.1 | 3.48 | 4.35 | 2.91 (n=3/4) | 5.78 (n=3/4) |
| core thickness, prediction  [length] | 0.18 | 0.284 | 0.347 | 0.34 (n=3/4) | 0.715 (n=3/4) |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.101 | 0.166 | 0.195 | 0.161 (n=3/4) | 0.257 (n=3/4) |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.131 | 0.295 | 0.44 | 0.492 (n=3/4) | 0.455 (n=3/4) |
| rollout grid velocity relL2 | 0.718 | 0.837 | 0.896 | 0.861 (n=3/4) | 0.923 (n=3/4) |
| rollout grid vorticity relL2 | 3.94 | 1.96 | 2.11 | 1.02 (n=3/4) | 6.66 (n=3/4) |
| centred linear-impulse drift vs truth | 0.234 | 0.266 | 0.383 | 0.202 (n=3/4) | 0.22 (n=3/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 3.9e-09 | 1.1e-08 | 8.39e-09 | 1.47e-08 (n=3/4) | 2.25e-08 (n=3/4) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.25 | 0.25 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.024 [1.04] | 0.174 [4.18] | 0.321 [8.80] | 1.12 | 2.61 | 6.65 | 0.080 | 0.543 | 0.947 |
| leapfrog_N160_d2p000_g0p500 | val | 0.045 [0.77] | 0.122 [2.37] | 0.104 [4.81] | 1.14 | 1.48 | 1.95 | 0.397 | 0.522 | 0.706 |
| leapfrog_N320_d0p750_g1p000 | val | 0.027 [1.33] | 0.115 [4.91] | 0.318 [10.22] | 1.13 | 3.54 | 15.37 | 0.088 | 0.427 | 0.914 |
| leapfrog_N640_d0p750_g1p000 | val | 0.026 [1.33] | 0.111 [4.91] | 0.331 [10.21] | 1.13 | 3.49 | 14.41 | 0.112 | 0.577 | 0.596 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.036 [0.71] | 0.089 [3.91] | 0.626 [8.68] | 1.11 | 1.42 | 2.31 | 0.158 | 0.594 | 0.780 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.030 [0.93] | 0.095 [4.00] | 0.450 [8.78] | 1.11 | 1.39 | 2.78 | 0.143 | 0.563 | 0.922 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.707 [1.09] | 2.405 [3.39] | - [6.88] | 4.51 | 11.08 | - | 1.059 | 1.066 | - |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.052 [0.72] | 0.209 [1.62] | 0.206 [3.34] | 1.23 | 1.89 | 3.34 | 0.462 | 0.895 | 0.818 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.194 [0.53] | 0.580 [1.89] | 0.550 [3.94] | 1.66 | 3.23 | 12.91 | 0.863 | 1.140 | 1.139 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.024 [1.35] | 0.083 [4.59] | 0.278 [9.40] | 1.06 | 1.37 | 6.67 | 0.070 | 0.453 | 0.940 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.063 [0.23] | 0.094 [0.78] | 0.121 [1.64] | 0.99 | 1.21 | 1.10 | 0.488 | 0.483 | 0.810 |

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
