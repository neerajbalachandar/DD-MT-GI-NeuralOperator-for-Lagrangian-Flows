# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/runs/vortex_gino_full/best_model.pt` (epoch 80), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (0) training cases | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|---|
| TF grid velocity relL2 | 0 | 1.571e-08 | 0 | 1.564e-08 |
| TF grid vorticity relL2 | 0.02456 | 0.02741 | 0.0298 | 0.05386 |
| TF velocity error share: vortex region | 0 | 1.394e-08 | 0 | 1.338e-08 |
| TF velocity error share: far field | 0 | 7.186e-09 | 0 | 8.09e-09 |
| TF particle velocity relL2 | 0.00115 | 0.0008995 | 0.001427 | 0.0008937 |
| TF particle velocity-gradient relL2 | 0.001234 | 0.001138 | 0.001666 | 0.0009438 |
| TF particle circulation-rate relL2 | 0.01891 | 0.01335 | 0.01854 | 0.01532 |
| rollout steps completed | 180 | 180 | 180 | 180 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (0) training cases  (8 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0169 | 0.0197 | 0.024 | 0.0275 | 0.0414 |
| persistence baseline: set distance / R0 | 0.984 | 2.18 | 3.64 | 5.06 | 7.97 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0251 | 0.0652 | 0.0835 | 0.088 | 0.0931 |
| ring centroid \|Δz\|  [length] | 0.00129 | 0.00401 | 0.0118 | 0.0194 | 0.0472 |
| ring radius \|ΔR\|  [length] | 0.000215 | 0.000616 | 0.00215 | 0.00333 | 0.00566 |
| core-thickness ratio pred/true | 1.01 | 1.03 | 1.05 | 1.07 | 1.98 |
| core thickness, prediction  [length] | 0.069 | 0.07 | 0.0709 | 0.0696 | 0.0619 |
| core thickness, truth  [length] | 0.0682 | 0.0683 | 0.068 | 0.065 | 0.0505 |
| ring asymmetry, prediction  [length] | 5.23e-07 | 5.68e-07 | 7.72e-06 | 0.000166 | 0.000748 |
| ring asymmetry, truth  [length] | 3.05e-05 | 4.28e-05 | 0.000102 | 0.000245 | 0.000455 |
| ring axis offset, prediction  [length] | 8.2e-07 | 1.28e-06 | 3.07e-06 | 9.8e-05 | 0.000893 |
| rollout grid velocity relL2 | 0.00926 | 0.0297 | 0.0598 | 0.0857 | 0.173 |
| rollout grid vorticity relL2 | 0.106 | 0.233 | 0.255 | 0.541 | 0.862 |
| centred linear-impulse drift vs truth | 0.000122 | 0.000306 | 0.00036 | 0.000921 | 0.00286 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 5.98e-07 | 6.18e-07 | 1.07e-05 | 0.000277 | 0.00063 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0169 | 0.0219 | 0.021 | 0.0236 | 0.0286 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0192 | 0.0676 | 0.0917 | 0.0784 | 0.0848 |
| ring centroid \|Δz\|  [length] | 0.000837 | 0.0036 | 0.00662 | 0.0128 | 0.0346 |
| ring radius \|ΔR\|  [length] | 0.000117 | 0.000741 | 0.00151 | 0.00205 | 0.00587 |
| core-thickness ratio pred/true | 1.01 | 1.02 | 1.03 | 1.05 | 1.1 |
| core thickness, prediction  [length] | 0.0676 | 0.0693 | 0.0672 | 0.067 | 0.0626 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 4.35e-07 | 5.9e-07 | 8.35e-06 | 0.000142 | 0.000623 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 6.53e-07 | 7.61e-07 | 1.86e-06 | 5.91e-05 | 0.00035 |
| rollout grid velocity relL2 | 0.00939 | 0.0248 | 0.0356 | 0.0514 | 0.175 |
| rollout grid vorticity relL2 | 0.0509 | 0.167 | 0.205 | 0.237 | 0.988 |
| centred linear-impulse drift vs truth | 0.000118 | 0.000203 | 0.000183 | 0.000748 | 0.0024 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 4.75e-07 | 4.71e-07 | 4.54e-06 | 0.000207 | 0.0002 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0246 | 0.0229 | 0.024 | 0.0258 | 0.0342 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0278 | 0.0896 | 0.0873 | 0.0853 | 0.0853 |
| ring centroid \|Δz\|  [length] | 0.00161 | 0.00872 | 0.007 | 0.0178 | 0.0482 |
| ring radius \|ΔR\|  [length] | 0.000282 | 0.00152 | 0.00248 | 0.0018 | 0.00675 |
| core-thickness ratio pred/true | 1.01 | 1.02 | 1.05 | 1.08 | 1.19 |
| core thickness, prediction  [length] | 0.0697 | 0.0714 | 0.0655 | 0.0658 | 0.0595 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 3.22e-07 | 3.72e-07 | 1.69e-05 | 0.0002 | 0.000569 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 3.58e-07 | 6.55e-07 | 5.77e-06 | 0.000116 | 0.000531 |
| rollout grid velocity relL2 | 0.00623 | 0.0674 | 0.0711 | 0.0723 | 0.214 |
| rollout grid vorticity relL2 | 0.0406 | 0.211 | 0.135 | 0.177 | 0.516 |
| centred linear-impulse drift vs truth | 2.07e-05 | 5.74e-05 | 0.000204 | 0.000889 | 0.00302 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 3.05e-07 | 3.11e-07 | 2.52e-05 | 0.000309 | 0.00061 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.00932 | 0.0115 | 0.0187 | 0.0203 | 0.0233 |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0111 | 0.0377 | 0.0606 | 0.0606 | 0.0887 |
| ring centroid \|Δz\|  [length] | 0.000436 | 0.00168 | 0.00383 | 0.00671 | 0.0177 |
| ring radius \|ΔR\|  [length] | 2.43e-05 | 0.000196 | 0.000596 | 0.000168 | 0.000497 |
| core-thickness ratio pred/true | 1.01 | 1.01 | 1.02 | 1.03 | 1.07 |
| core thickness, prediction  [length] | 0.0949 | 0.0941 | 0.0913 | 0.0894 | 0.0884 |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0133 | 0.0132 | 0.0108 | 0.0085 | 0.00855 |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.000751 | 0.00157 | 0.00197 | 0.00216 | 0.00223 |
| rollout grid velocity relL2 | 0.00414 | 0.0119 | 0.0285 | 0.0276 | 0.0623 |
| rollout grid vorticity relL2 | 0.0677 | 0.0709 | 0.1 | 0.117 | 0.322 |
| centred linear-impulse drift vs truth | 9.05e-05 | 0.000215 | 0.000367 | 0.00077 | 0.00112 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 6e-07 | 1.87e-06 | 3.67e-06 | 4.53e-05 | 0.0002 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| isolated_N320_g20p000_sigma0p080 | train | 0.020 [1.13] | 0.023 [3.51] | 0.122 [7.23] | 1.03 | 1.12 | 8.61 | 0.015 | 0.080 | 0.528 |
| leapfrog_N160_d0p750_g0p500 | train | 0.011 [0.74] | 0.019 [3.62] | 0.035 [7.72] | 1.01 | 1.02 | 1.15 | 0.003 | 0.030 | 0.227 |
| leapfrog_N160_d1p000_g0p750 | train | 0.016 [1.08] | 0.027 [3.86] | 0.028 [8.11] | 1.01 | 1.03 | 1.06 | 0.008 | 0.030 | 0.066 |
| leapfrog_N160_d2p000_g1p000 | train | 0.022 [0.91] | 0.030 [3.29] | 0.026 [7.63] | 1.01 | 1.05 | 0.55 | 0.015 | 0.176 | 0.141 |
| leapfrog_N320_d0p750_g0p750 | train | 0.014 [1.04] | 0.024 [4.18] | 0.028 [8.82] | 1.01 | 1.03 | 1.06 | 0.006 | 0.036 | 0.083 |
| leapfrog_N320_d1p000_g0p500 | train | 0.012 [0.81] | 0.019 [2.77] | 0.032 [7.07] | 1.01 | 1.03 | 1.12 | 0.010 | 0.021 | 0.081 |
| leapfrog_N320_d1p000_g1p000 | train | 0.023 [1.35] | 0.025 [4.60] | 0.032 [9.41] | 1.01 | 1.05 | 1.17 | 0.009 | 0.077 | 0.140 |
| leapfrog_N320_d1p250_g0p750 | train | 0.017 [0.82] | 0.025 [3.26] | 0.029 [7.75] | 1.01 | 1.03 | 1.14 | 0.009 | 0.027 | 0.116 |
| leapfrog_N160_d0p750_g0p750 | val | 0.014 [1.04] | 0.022 [4.18] | 0.029 [8.80] | 1.01 | 1.02 | 1.08 | 0.006 | 0.028 | 0.097 |
| leapfrog_N160_d2p000_g0p500 | val | 0.012 [0.77] | 0.017 [2.37] | 0.025 [4.81] | 1.01 | 1.02 | 1.08 | 0.015 | 0.050 | 0.219 |
| leapfrog_N320_d0p750_g1p000 | val | 0.021 [1.33] | 0.023 [4.91] | 0.033 [10.22] | 1.01 | 1.04 | 1.12 | 0.007 | 0.024 | 0.263 |
| leapfrog_N640_d0p750_g1p000 | val | 0.021 [1.33] | 0.022 [4.91] | 0.028 [10.21] | 1.01 | 1.03 | 1.13 | 0.009 | 0.040 | 0.120 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.025 [0.71] | 0.025 [3.91] | 0.039 [8.68] | 1.01 | 1.05 | 1.24 | 0.007 | 0.078 | 0.230 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.025 [0.93] | 0.023 [4.00] | 0.029 [8.78] | 1.01 | 1.05 | 1.14 | 0.006 | 0.065 | 0.197 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.022 [1.09] | 0.020 [3.39] | 0.029 [6.88] | 1.01 | 1.05 | 1.17 | 0.005 | 0.074 | 0.100 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.011 [0.72] | 0.013 [1.62] | 0.016 [3.34] | 1.01 | 1.02 | 1.07 | 0.009 | 0.028 | 0.101 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.001 [0.53] | 0.020 [1.89] | 0.028 [3.94] | 1.00 | 1.00 | 1.00 | 0.001 | 0.008 | 0.033 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.022 [1.35] | 0.025 [4.59] | 0.031 [9.40] | 1.01 | 1.05 | 1.17 | 0.009 | 0.036 | 0.170 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.003 [0.23] | 0.021 [0.78] | 0.020 [1.64] | 1.00 | 1.01 | 1.03 | 0.002 | 0.004 | 0.016 |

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
