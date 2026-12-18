# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/runs/ablation_stretching/best_model.pt` (epoch 78), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 0.05769 | 0.04762 | 0.3647 |
| TF grid vorticity relL2 | 0.08132 | 0.0458 | 0.7008 |
| TF velocity error share: vortex region | 0.04198 | 0.03362 | 0.2669 |
| TF velocity error share: far field | 0.03838 | 0.03339 | 0.2378 |
| TF particle velocity relL2 | 0.02693 | 0.02281 | 0.2278 |
| TF particle velocity-gradient relL2 | 0.03912 | 0.0281 | 0.2107 |
| TF particle circulation-rate relL2 | 0.3071 | 0.3038 | 0.6589 |
| rollout steps completed | 126.8 | 175 | 106.2 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0353 | 0.106 | 0.213 | 0.518 (n=1/4) | 0.788 (n=1/4) |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0945 | 0.18 | 0.395 | 0.607 (n=1/4) | 0.984 (n=1/4) |
| ring centroid \|Δz\|  [length] | 0.0307 | 0.076 | 0.221 | 0.554 (n=1/4) | 0.829 (n=1/4) |
| ring radius \|ΔR\|  [length] | 0.0187 | 0.0652 | 0.136 | 0.0888 (n=1/4) | 0.078 (n=1/4) |
| core-thickness ratio pred/true | 1.07 | 1.4 | 3.59 | 2.6 (n=1/4) | 5.07 (n=1/4) |
| core thickness, prediction  [length] | 0.0716 | 0.0942 | 0.237 | 0.169 (n=1/4) | 0.327 (n=1/4) |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0137 | 0.0428 | 0.155 | 0.0983 (n=1/4) | 0.207 (n=1/4) |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0216 | 0.114 | 0.233 | 0.34 (n=1/4) | 0.569 (n=1/4) |
| rollout grid velocity relL2 | 0.229 | 0.546 | 0.703 | 1.15 (n=1/4) | 1.32 (n=1/4) |
| rollout grid vorticity relL2 | 0.475 | 1.88 | 6.28 | 6.78 (n=1/4) | 1.07 (n=1/4) |
| centred linear-impulse drift vs truth | 0.0207 | 0.0438 | 0.0828 | 0.0304 (n=1/4) | 0.187 (n=1/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00383 | 0.0123 | 0.0219 | 0.0455 (n=1/4) | 0.081 (n=1/4) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.75 | 0.75 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0256 | 0.0405 | 0.0616 | 0.144 | 0.277 (n=1/2) |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0935 | 0.104 | 0.135 | 0.228 | 0.378 (n=1/2) |
| ring centroid \|Δz\|  [length] | 0.00836 | 0.0354 | 0.0646 | 0.148 | 0.158 (n=1/2) |
| ring radius \|ΔR\|  [length] | 0.00853 | 0.0158 | 0.0178 | 0.0207 | 0.139 (n=1/2) |
| core-thickness ratio pred/true | 1.04 | 1.1 | 1.34 | 1.63 | 3.12 (n=1/2) |
| core thickness, prediction  [length] | 0.0721 | 0.0778 | 0.0834 | 0.0984 | 0.153 (n=1/2) |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.00768 | 0.0164 | 0.0286 | 0.0476 | 0.0878 (n=1/2) |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.00975 | 0.0366 | 0.0796 | 0.161 | 0.474 (n=1/2) |
| rollout grid velocity relL2 | 0.099 | 0.195 | 0.354 | 0.642 | 1.05 (n=1/2) |
| rollout grid vorticity relL2 | 0.282 | 0.58 | 0.853 | 1.02 | 1.18 (n=1/2) |
| centred linear-impulse drift vs truth | 0.0147 | 0.0148 | 0.0207 | 0.0432 | 0.0871 (n=1/2) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00309 | 0.00506 | 0.00884 | 0.0143 | 0.0556 (n=1/2) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.50 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.269 (n=3/4) | 0.156 (n=2/4) | 0.218 (n=2/4) | 0.295 (n=2/4) | 0.357 (n=2/4) |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.38 (n=3/4) | 0.237 (n=2/4) | 0.309 (n=2/4) | 0.396 (n=2/4) | 0.503 (n=2/4) |
| ring centroid \|Δz\|  [length] | 0.271 (n=3/4) | 0.127 (n=2/4) | 0.174 (n=2/4) | 0.205 (n=2/4) | 0.277 (n=2/4) |
| ring radius \|ΔR\|  [length] | 0.0491 (n=3/4) | 0.052 (n=2/4) | 0.0501 (n=2/4) | 0.0471 (n=2/4) | 0.0475 (n=2/4) |
| core-thickness ratio pred/true | 2.4 (n=3/4) | 2.06 (n=2/4) | 2.75 (n=2/4) | 3.65 (n=2/4) | 5.16 (n=2/4) |
| core thickness, prediction  [length] | 0.174 (n=3/4) | 0.157 (n=2/4) | 0.195 (n=2/4) | 0.253 (n=2/4) | 0.35 (n=2/4) |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.105 (n=3/4) | 0.0936 (n=2/4) | 0.126 (n=2/4) | 0.17 (n=2/4) | 0.234 (n=2/4) |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.0473 (n=3/4) | 0.0327 (n=2/4) | 0.132 (n=2/4) | 0.142 (n=2/4) | 0.128 (n=2/4) |
| rollout grid velocity relL2 | 0.716 (n=3/4) | 0.715 (n=2/4) | 0.774 (n=2/4) | 0.867 (n=2/4) | 1.12 (n=2/4) |
| rollout grid vorticity relL2 | 5.93 (n=3/4) | 2.68 (n=2/4) | 3.25 (n=2/4) | 1.62 (n=2/4) | 9.47 (n=2/4) |
| centred linear-impulse drift vs truth | 0.139 (n=3/4) | 0.057 (n=2/4) | 0.0921 (n=2/4) | 0.0709 (n=2/4) | 0.25 (n=2/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.0106 (n=3/4) | 0.0239 (n=2/4) | 0.035 (n=2/4) | 0.0221 (n=2/4) | 0.047 (n=2/4) |
| rollout diverged by this step (fraction of cases) | 0.25 | 0.50 | 0.50 | 0.50 | 0.50 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.028 [1.04] | 0.167 [4.18] | - [8.80] | 0.97 | 3.82 | - | 0.128 | 0.674 | - |
| leapfrog_N160_d2p000_g0p500 | val | 0.057 [0.77] | 0.351 [2.37] | 0.788 [4.81] | 1.17 | 2.18 | 5.07 | 0.532 | 0.910 | 1.315 |
| leapfrog_N320_d0p750_g1p000 | val | 0.029 [1.33] | 0.169 [4.91] | - [10.22] | 1.06 | 4.25 | - | 0.126 | 0.532 | - |
| leapfrog_N640_d0p750_g1p000 | val | 0.028 [1.33] | 0.165 [4.91] | - [10.21] | 1.06 | 4.10 | - | 0.129 | 0.695 | - |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.027 [0.71] | 0.081 [3.91] | 0.277 [8.68] | 1.03 | 1.38 | 3.12 | 0.121 | 0.428 | 1.047 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.024 [0.93] | 0.042 [4.00] | - [8.78] | 1.05 | 1.31 | - | 0.077 | 0.280 | - |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.641 [1.09] | - [3.39] | - [6.88] | 4.44 | - | - | 1.088 | - | - |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.075 [0.72] | 0.320 [1.62] | 0.531 [3.34] | 1.50 | 3.69 | 8.19 | 0.483 | 0.978 | 1.339 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | - [0.53] | - [1.89] | - [3.94] | - | - | - | - | - | - |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.026 [1.35] | 0.078 [4.59] | - [9.40] | 1.00 | 1.31 | - | 0.114 | 0.414 | - |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.090 [0.23] | 0.116 [0.78] | 0.182 [1.64] | 1.27 | 1.82 | 2.14 | 0.576 | 0.570 | 0.900 |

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
