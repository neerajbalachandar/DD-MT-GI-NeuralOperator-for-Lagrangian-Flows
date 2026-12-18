# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/ablation_absolute_frame_eq_ft/best_model.pt` (epoch 14), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 0.09608 | 0.09929 | 0.3284 |
| TF grid vorticity relL2 | 0.08836 | 0.04712 | 0.6984 |
| TF velocity error share: vortex region | 0.08653 | 0.09074 | 0.2988 |
| TF velocity error share: far field | 0.04083 | 0.03895 | 0.1295 |
| TF particle velocity relL2 | 0.03481 | 0.02563 | 0.1994 |
| TF particle velocity-gradient relL2 | 0.04076 | 0.02789 | 0.2612 |
| TF particle circulation-rate relL2 | 0.05783 | 0.06274 | 0.5238 |
| rollout steps completed | 180 | 180 | 172.2 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0284 | 0.0733 | 0.156 | 0.212 | 0.41 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0648 | 0.143 | 0.244 | 0.398 | 0.79 |
| ring centroid \|Δz\|  [length] | 0.0259 | 0.0999 | 0.178 | 0.272 | 0.628 |
| ring radius \|ΔR\|  [length] | 0.0102 | 0.0194 | 0.0815 | 0.12 | 0.19 |
| core-thickness ratio pred/true | 1 | 1.21 | 1.85 | 3.75 | 13.9 |
| core thickness, prediction  [length] | 0.0673 | 0.0807 | 0.12 | 0.237 | 0.759 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0112 | 0.0275 | 0.0566 | 0.122 | 0.321 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.00903 | 0.022 | 0.077 | 0.108 | 0.181 |
| rollout grid velocity relL2 | 0.15 | 0.442 | 0.591 | 0.791 | 0.796 |
| rollout grid vorticity relL2 | 0.357 | 3.18 | 4.87 | 4.01 | 23.7 |
| centred linear-impulse drift vs truth | 0.00539 | 0.0174 | 0.0615 | 0.171 | 0.461 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 4.18e-09 | 5.41e-09 | 9.06e-09 | 7.25e-09 | 1.32e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0302 | 0.066 | 0.0503 | 0.126 | 0.235 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0899 | 0.135 | 0.115 | 0.208 | 0.415 |
| ring centroid \|Δz\|  [length] | 0.0312 | 0.089 | 0.0405 | 0.108 | 0.174 |
| ring radius \|ΔR\|  [length] | 0.0234 | 0.0213 | 0.0323 | 0.0254 | 0.0511 |
| core-thickness ratio pred/true | 0.947 | 0.959 | 1.3 | 2.33 | 8.17 |
| core thickness, prediction  [length] | 0.0652 | 0.066 | 0.0802 | 0.146 | 0.421 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.0054 | 0.0107 | 0.0336 | 0.0805 | 0.224 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.00416 | 0.0116 | 0.0241 | 0.0477 | 0.0881 |
| rollout grid velocity relL2 | 0.15 | 0.273 | 0.359 | 0.618 | 0.742 |
| rollout grid vorticity relL2 | 0.371 | 0.707 | 0.532 | 1 | 1.34 |
| centred linear-impulse drift vs truth | 0.0056 | 0.022 | 0.0378 | 0.0623 | 0.247 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 5.86e-09 | 7.77e-09 | 7.3e-09 | 8.77e-09 | 1.77e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.26 | 0.507 | 0.732 | 0.919 | 1.42 (n=3/4) |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.357 | 0.661 | 0.945 | 1.22 | 1.85 (n=3/4) |
| ring centroid \|Δz\|  [length] | 0.349 | 0.657 | 0.961 | 1.27 | 1.74 (n=3/4) |
| ring radius \|ΔR\|  [length] | 0.0643 | 0.121 | 0.143 | 0.204 | 0.111 (n=3/4) |
| core-thickness ratio pred/true | 1.35 | 2.5 | 3.58 | 4.81 | 6.82 (n=3/4) |
| core thickness, prediction  [length] | 0.133 | 0.234 | 0.331 | 0.441 | 0.399 (n=3/4) |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0646 | 0.116 | 0.159 | 0.197 | 0.179 (n=3/4) |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.0353 | 0.0545 | 0.0865 | 0.104 | 0.202 (n=3/4) |
| rollout grid velocity relL2 | 0.572 | 0.692 | 0.806 | 0.864 | 0.893 (n=3/4) |
| rollout grid vorticity relL2 | 2.65 | 1.26 | 1.45 | 1.35 | 19.8 (n=3/4) |
| centred linear-impulse drift vs truth | 0.19 | 0.373 | 0.377 | 0.479 | 0.54 (n=3/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 5.42e-09 | 9.86e-09 | 1.51e-08 | 1.51e-08 | 1.23e-08 (n=3/4) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.25 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.022 [1.04] | 0.115 [4.18] | 0.228 [8.80] | 0.98 | 1.53 | 7.42 | 0.084 | 0.470 | 0.657 |
| leapfrog_N160_d2p000_g0p500 | val | 0.041 [0.77] | 0.191 [2.37] | 0.428 [4.81] | 1.10 | 1.54 | 6.11 | 0.242 | 0.670 | 1.004 |
| leapfrog_N320_d0p750_g1p000 | val | 0.026 [1.33] | 0.163 [4.91] | 0.544 [10.22] | 0.97 | 2.17 | 20.27 | 0.123 | 0.579 | 0.874 |
| leapfrog_N640_d0p750_g1p000 | val | 0.025 [1.33] | 0.156 [4.91] | 0.439 [10.21] | 0.97 | 2.16 | 21.78 | 0.153 | 0.645 | 0.650 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.034 [0.71] | 0.047 [3.91] | 0.199 [8.68] | 0.95 | 1.19 | 8.67 | 0.158 | 0.248 | 0.740 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.027 [0.93] | 0.054 [4.00] | 0.271 [8.78] | 0.94 | 1.40 | 7.68 | 0.142 | 0.469 | 0.745 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.667 [1.09] | 1.996 [3.39] | 3.746 [6.88] | 1.53 | 6.02 | 12.71 | 0.755 | 0.915 | 1.103 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.032 [0.72] | 0.199 [1.62] | 0.442 [3.34] | 1.09 | 2.23 | 5.97 | 0.189 | 0.873 | 1.091 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.292 [0.53] | 0.640 [1.89] | - [3.94] | 1.82 | 4.83 | - | 0.947 | 0.988 | - |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.026 [1.35] | 0.078 [4.59] | 0.283 [9.40] | 0.93 | 1.31 | 9.62 | 0.125 | 0.421 | 0.852 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.050 [0.23] | 0.094 [0.78] | 0.064 [1.64] | 0.96 | 1.25 | 1.79 | 0.399 | 0.448 | 0.486 |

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
