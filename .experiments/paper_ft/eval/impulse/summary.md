# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/vortex_gino_finetune/best_model.pt` (epoch 13), integrator rk4 with 2 substeps per saved interval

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
| rollout steps completed | 180 | 180 | 163.2 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0342 | 0.101 | 0.209 | 0.255 | 0.592 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0877 | 0.171 | 0.338 | 0.419 | 0.909 |
| ring centroid \|Δz\|  [length] | 0.0371 | 0.0939 | 0.244 | 0.306 | 0.747 |
| ring radius \|ΔR\|  [length] | 0.0141 | 0.0491 | 0.104 | 0.133 | 0.182 |
| core-thickness ratio pred/true | 0.985 | 1.19 | 2.32 | 2.63 | 7.32 |
| core thickness, prediction  [length] | 0.0661 | 0.0799 | 0.15 | 0.167 | 0.408 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.00948 | 0.0289 | 0.0857 | 0.0705 | 0.163 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0113 | 0.0507 | 0.155 | 0.13 | 0.297 |
| rollout grid velocity relL2 | 0.247 | 0.466 | 0.728 | 0.874 | 1.07 |
| rollout grid vorticity relL2 | 0.443 | 0.941 | 8.93 | 4.64 | 3.77 |
| centred linear-impulse drift vs truth | 0.000142 | 0.000259 | 0.000279 | 0.000205 | 0.000272 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 2.97e-09 | 3.28e-09 | 2.12e-08 | 3.83e-08 | 1.16e-07 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0252 | 0.0518 | 0.052 | 0.129 | 0.313 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0804 | 0.119 | 0.109 | 0.196 | 0.538 |
| ring centroid \|Δz\|  [length] | 0.0144 | 0.0725 | 0.0403 | 0.0797 | 0.4 |
| ring radius \|ΔR\|  [length] | 0.0114 | 0.0106 | 0.0274 | 0.0447 | 0.119 |
| core-thickness ratio pred/true | 0.972 | 0.961 | 1.16 | 2.47 | 5.57 |
| core thickness, prediction  [length] | 0.0673 | 0.068 | 0.0728 | 0.157 | 0.287 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.00835 | 0.0138 | 0.0329 | 0.11 | 0.188 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.00955 | 0.0352 | 0.0367 | 0.133 | 0.179 |
| rollout grid velocity relL2 | 0.1 | 0.268 | 0.305 | 0.62 | 0.821 |
| rollout grid vorticity relL2 | 0.176 | 0.78 | 0.761 | 1.13 | 1.16 |
| centred linear-impulse drift vs truth | 5.73e-05 | 0.000148 | 0.000192 | 0.000255 | 0.000555 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 7.2e-09 | 8.34e-09 | 1.99e-08 | 2.48e-08 | 1.11e-07 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.241 | 0.547 | 0.824 | 1.3 (n=3/4) | 1.95 (n=3/4) |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.349 | 0.711 | 1.05 | 1.57 (n=3/4) | 2.34 (n=3/4) |
| ring centroid \|Δz\|  [length] | 0.305 | 0.607 | 0.957 | 1.57 (n=3/4) | 2.31 (n=3/4) |
| ring radius \|ΔR\|  [length] | 0.0527 | 0.0618 | 0.0637 | 0.0419 (n=3/4) | 0.0499 (n=3/4) |
| core-thickness ratio pred/true | 2.01 | 3.64 | 4.7 | 5.56 (n=3/4) | 7.07 (n=3/4) |
| core thickness, prediction  [length] | 0.173 | 0.308 | 0.388 | 0.347 (n=3/4) | 0.393 (n=3/4) |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0979 | 0.168 | 0.202 | 0.149 (n=3/4) | 0.165 (n=3/4) |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.111 | 0.195 | 0.285 | 0.13 (n=3/4) | 0.156 (n=3/4) |
| rollout grid velocity relL2 | 0.786 | 0.928 | 0.975 | 0.878 (n=3/4) | 1.03 (n=3/4) |
| rollout grid vorticity relL2 | 4.6 | 1.38 | 2.29 | 1.99 (n=3/4) | 7.78 (n=3/4) |
| centred linear-impulse drift vs truth | 0.000975 | 0.0021 | 0.0033 | 0.00504 (n=3/4) | 0.00669 (n=3/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 6.67e-09 | 1.85e-08 | 2.58e-08 | 1.42e-08 (n=3/4) | 2.24e-08 (n=3/4) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.25 | 0.25 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.025 [1.04] | 0.192 [4.18] | 0.345 [8.80] | 0.98 | 1.84 | 4.25 | 0.114 | 0.613 | 1.089 |
| leapfrog_N160_d2p000_g0p500 | val | 0.063 [0.77] | 0.320 [2.37] | 0.508 [4.81] | 1.00 | 1.44 | 2.22 | 0.666 | 0.932 | 1.061 |
| leapfrog_N320_d0p750_g1p000 | val | 0.025 [1.33] | 0.165 [4.91] | 0.742 [10.22] | 0.98 | 2.99 | 10.04 | 0.099 | 0.618 | 1.337 |
| leapfrog_N640_d0p750_g1p000 | val | 0.023 [1.33] | 0.158 [4.91] | 0.772 [10.21] | 0.98 | 3.00 | 12.76 | 0.107 | 0.750 | 0.795 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.029 [0.71] | 0.060 [3.91] | 0.333 [8.68] | 0.96 | 1.08 | 3.66 | 0.128 | 0.338 | 0.681 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.021 [0.93] | 0.044 [4.00] | 0.294 [8.78] | 0.98 | 1.24 | 7.49 | 0.073 | 0.272 | 0.961 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.718 [1.09] | 2.552 [3.39] | 5.307 [6.88] | 4.40 | 11.73 | 17.35 | 1.069 | 1.049 | 1.049 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.064 [0.72] | 0.337 [1.62] | 0.365 [3.34] | 1.10 | 1.73 | 2.92 | 0.653 | 1.079 | 1.076 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.120 [0.53] | 0.306 [1.89] | - [3.94] | 1.58 | 4.17 | - | 0.936 | 1.245 | - |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.023 [1.35] | 0.085 [4.59] | 0.250 [9.40] | 0.91 | 1.00 | 5.29 | 0.080 | 0.414 | 1.016 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.064 [0.23] | 0.103 [0.78] | 0.164 [1.64] | 0.96 | 1.17 | 0.94 | 0.485 | 0.526 | 0.952 |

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
