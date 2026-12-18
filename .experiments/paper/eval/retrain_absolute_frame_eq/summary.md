# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/runs/ablation_absolute_frame_eq/best_model.pt` (epoch 80), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 0.09612 | 0.1035 | 0.3375 |
| TF grid vorticity relL2 | 0.08402 | 0.05272 | 0.7198 |
| TF velocity error share: vortex region | 0.07928 | 0.08163 | 0.2581 |
| TF velocity error share: far field | 0.05286 | 0.06228 | 0.2116 |
| TF particle velocity relL2 | 0.03728 | 0.02977 | 0.1992 |
| TF particle velocity-gradient relL2 | 0.04373 | 0.03142 | 0.256 |
| TF particle circulation-rate relL2 | 0.06382 | 0.06646 | 0.5299 |
| rollout steps completed | 180 | 180 | 160.2 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0275 | 0.0711 | 0.161 | 0.213 | 0.488 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0818 | 0.145 | 0.273 | 0.429 | 0.969 |
| ring centroid \|Δz\|  [length] | 0.0145 | 0.0836 | 0.162 | 0.254 | 0.744 |
| ring radius \|ΔR\|  [length] | 0.00857 | 0.022 | 0.076 | 0.126 | 0.177 |
| core-thickness ratio pred/true | 1.08 | 1.43 | 2.49 | 4.77 | 14.2 |
| core thickness, prediction  [length] | 0.0727 | 0.0954 | 0.163 | 0.303 | 0.783 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0139 | 0.0396 | 0.0835 | 0.141 | 0.324 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0125 | 0.0331 | 0.0976 | 0.0927 | 0.245 |
| rollout grid velocity relL2 | 0.132 | 0.429 | 0.608 | 0.728 | 0.894 |
| rollout grid vorticity relL2 | 0.291 | 2.38 | 3.2 | 2.91 | 39.3 |
| centred linear-impulse drift vs truth | 0.00476 | 0.0188 | 0.059 | 0.152 | 0.479 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00384 | 0.0123 | 0.0413 | 0.0469 | 0.204 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0341 | 0.093 | 0.0747 | 0.135 | 0.564 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0904 | 0.159 | 0.154 | 0.258 | 1.16 |
| ring centroid \|Δz\|  [length] | 0.0392 | 0.105 | 0.0475 | 0.106 | 0.936 |
| ring radius \|ΔR\|  [length] | 0.0265 | 0.0348 | 0.033 | 0.0449 | 0.156 |
| core-thickness ratio pred/true | 0.975 | 1.1 | 2.21 | 3.72 | 13.9 |
| core thickness, prediction  [length] | 0.0672 | 0.0748 | 0.133 | 0.235 | 0.707 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.00791 | 0.021 | 0.073 | 0.119 | 0.332 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.00664 | 0.0173 | 0.0313 | 0.0914 | 0.131 |
| rollout grid velocity relL2 | 0.185 | 0.31 | 0.381 | 0.503 | 0.853 |
| rollout grid vorticity relL2 | 0.438 | 0.722 | 0.837 | 1 | 1.01 |
| centred linear-impulse drift vs truth | 0.00634 | 0.0345 | 0.061 | 0.11 | 0.313 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.0029 | 0.0175 | 0.0389 | 0.0591 | 0.0986 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.24 | 0.471 | 0.693 | 0.906 (n=3/4) | 1.34 (n=3/4) |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.347 | 0.64 | 0.915 | 1.16 (n=3/4) | 1.76 (n=3/4) |
| ring centroid \|Δz\|  [length] | 0.323 | 0.619 | 0.917 | 1.03 (n=3/4) | 1.54 (n=3/4) |
| ring radius \|ΔR\|  [length] | 0.0545 | 0.114 | 0.153 | 0.0692 (n=3/4) | 0.0907 (n=3/4) |
| core-thickness ratio pred/true | 1.46 | 2.54 | 3.59 | 4.76 (n=3/4) | 8.37 (n=3/4) |
| core thickness, prediction  [length] | 0.144 | 0.239 | 0.335 | 0.308 (n=3/4) | 0.509 (n=3/4) |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0657 | 0.0977 | 0.119 | 0.121 (n=3/4) | 0.166 (n=3/4) |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.0524 | 0.0629 | 0.097 | 0.0701 (n=3/4) | 0.108 (n=3/4) |
| rollout grid velocity relL2 | 0.569 | 0.674 | 0.79 | 0.746 (n=3/4) | 0.861 (n=3/4) |
| rollout grid vorticity relL2 | 2.47 | 1.24 | 1.3 | 1.28 (n=3/4) | 12.2 (n=3/4) |
| centred linear-impulse drift vs truth | 0.18 | 0.34 | 0.395 | 0.338 (n=3/4) | 0.359 (n=3/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.0207 | 0.0403 | 0.0528 | 0.0726 (n=3/4) | 0.102 (n=3/4) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.25 | 0.25 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.022 [1.04] | 0.132 [4.18] | 0.273 [8.80] | 1.04 | 1.86 | 10.66 | 0.078 | 0.507 | 0.708 |
| leapfrog_N160_d2p000_g0p500 | val | 0.038 [0.77] | 0.237 [2.37] | 0.356 [4.81] | 1.22 | 2.02 | 6.91 | 0.217 | 0.764 | 0.940 |
| leapfrog_N320_d0p750_g1p000 | val | 0.026 [1.33] | 0.141 [4.91] | 0.755 [10.22] | 1.04 | 3.08 | 19.58 | 0.108 | 0.508 | 0.949 |
| leapfrog_N640_d0p750_g1p000 | val | 0.024 [1.33] | 0.133 [4.91] | 0.567 [10.21] | 1.04 | 3.02 | 19.78 | 0.124 | 0.655 | 0.977 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.037 [0.71] | 0.084 [3.91] | 0.746 [8.68] | 0.99 | 2.13 | 9.13 | 0.174 | 0.361 | 0.902 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.031 [0.93] | 0.065 [4.00] | 0.381 [8.78] | 0.96 | 2.29 | 18.64 | 0.196 | 0.401 | 0.804 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.624 [1.09] | 1.846 [3.39] | 3.454 [6.88] | 1.62 | 5.10 | 11.34 | 0.746 | 0.874 | 0.923 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.035 [0.72] | 0.171 [1.62] | 0.499 [3.34] | 1.21 | 2.89 | 11.84 | 0.222 | 0.852 | 1.200 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.250 [0.53] | 0.659 [1.89] | - [3.94] | 2.00 | 4.98 | - | 0.910 | 0.980 | - |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.025 [1.35] | 0.079 [4.59] | 0.314 [9.40] | 0.96 | 1.55 | 14.11 | 0.107 | 0.406 | 0.805 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.050 [0.23] | 0.096 [0.78] | 0.062 [1.64] | 1.00 | 1.38 | 1.94 | 0.396 | 0.455 | 0.459 |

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
