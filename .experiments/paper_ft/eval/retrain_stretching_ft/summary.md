# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/ablation_stretching_ft/best_model.pt` (epoch 3), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 0.05773 | 0.04705 | 0.3617 |
| TF grid vorticity relL2 | 0.09055 | 0.0441 | 0.7445 |
| TF velocity error share: vortex region | 0.04442 | 0.03599 | 0.3037 |
| TF velocity error share: far field | 0.03556 | 0.03006 | 0.1818 |
| TF particle velocity relL2 | 0.02613 | 0.02172 | 0.2227 |
| TF particle velocity-gradient relL2 | 0.03935 | 0.02905 | 0.2161 |
| TF particle circulation-rate relL2 | 0.3059 | 0.3029 | 0.6457 |
| rollout steps completed | 115.8 | 180 | 97.5 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0352 | 0.111 | 0.315 (n=2/4) | 0.682 (n=1/4) | 1.04 (n=1/4) |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0969 | 0.168 | 0.391 (n=2/4) | 0.738 (n=1/4) | 1.1 (n=1/4) |
| ring centroid \|Δz\|  [length] | 0.034 | 0.0955 | 0.318 (n=2/4) | 0.707 (n=1/4) | 1.08 (n=1/4) |
| ring radius \|ΔR\|  [length] | 0.0113 | 0.0406 | 0.0797 (n=2/4) | 0.0743 (n=1/4) | 0.131 (n=1/4) |
| core-thickness ratio pred/true | 0.89 | 1.03 | 2.21 (n=2/4) | 1.68 (n=1/4) | 2.14 (n=1/4) |
| core thickness, prediction  [length] | 0.0598 | 0.0694 | 0.144 (n=2/4) | 0.109 (n=1/4) | 0.139 (n=1/4) |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0124 | 0.0365 | 0.0977 (n=2/4) | 0.0771 (n=1/4) | 0.104 (n=1/4) |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0185 | 0.0826 | 0.129 (n=2/4) | 0.252 (n=1/4) | 0.288 (n=1/4) |
| rollout grid velocity relL2 | 0.253 | 0.542 | 0.832 (n=2/4) | 1.27 (n=1/4) | 1.2 (n=1/4) |
| rollout grid vorticity relL2 | 0.575 | 3.07 | 1.69 (n=2/4) | 33 (n=1/4) | 1 (n=1/4) |
| centred linear-impulse drift vs truth | 0.0213 | 0.0418 | 0.06 (n=2/4) | 0.0661 (n=1/4) | 0.13 (n=1/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 3.91e-09 | 5.07e-09 | 1.11e-08 (n=2/4) | 5.76e-09 (n=1/4) | 1.86e-09 (n=1/4) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.50 | 0.75 | 0.75 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0271 | 0.0629 | 0.111 | 0.351 | 0.453 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0853 | 0.125 | 0.168 | 0.403 | 0.88 |
| ring centroid \|Δz\|  [length] | 0.015 | 0.0907 | 0.122 | 0.344 | 0.725 |
| ring radius \|ΔR\|  [length] | 0.0141 | 0.0201 | 0.0549 | 0.142 | 0.204 |
| core-thickness ratio pred/true | 0.876 | 0.782 | 1.09 | 1.8 | 5.02 |
| core thickness, prediction  [length] | 0.0609 | 0.0563 | 0.0674 | 0.108 | 0.254 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.00594 | 0.0152 | 0.0368 | 0.0726 | 0.186 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.00665 | 0.0208 | 0.0767 | 0.141 | 0.339 |
| rollout grid velocity relL2 | 0.119 | 0.352 | 0.574 | 0.891 | 1.02 |
| rollout grid vorticity relL2 | 0.316 | 1.61 | 1.67 | 1.24 | 1.26 |
| centred linear-impulse drift vs truth | 0.014 | 0.0189 | 0.0291 | 0.0757 | 0.147 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 4.89e-09 | 7.72e-09 | 4.53e-09 | 5.34e-09 | 1.18e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.266 (n=3/4) | 0.191 (n=2/4) | 0.249 (n=2/4) | 0.331 (n=2/4) | 0.216 (n=1/4) |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.375 (n=3/4) | 0.266 (n=2/4) | 0.33 (n=2/4) | 0.412 (n=2/4) | 0.296 (n=1/4) |
| ring centroid \|Δz\|  [length] | 0.267 (n=3/4) | 0.158 (n=2/4) | 0.229 (n=2/4) | 0.283 (n=2/4) | 0.185 (n=1/4) |
| ring radius \|ΔR\|  [length] | 0.0474 (n=3/4) | 0.0589 (n=2/4) | 0.0589 (n=2/4) | 0.0527 (n=2/4) | 0.00571 (n=1/4) |
| core-thickness ratio pred/true | 2.38 (n=3/4) | 1.9 (n=2/4) | 2.24 (n=2/4) | 2.98 (n=2/4) | 2.56 (n=1/4) |
| core thickness, prediction  [length] | 0.172 (n=3/4) | 0.146 (n=2/4) | 0.163 (n=2/4) | 0.21 (n=2/4) | 0.205 (n=1/4) |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.109 (n=3/4) | 0.0927 (n=2/4) | 0.107 (n=2/4) | 0.152 (n=2/4) | 0.105 (n=1/4) |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.0549 (n=3/4) | 0.0416 (n=2/4) | 0.0904 (n=2/4) | 0.141 (n=2/4) | 0.0939 (n=1/4) |
| rollout grid velocity relL2 | 0.764 (n=3/4) | 0.861 (n=2/4) | 0.845 (n=2/4) | 0.95 (n=2/4) | 0.897 (n=1/4) |
| rollout grid vorticity relL2 | 5.77 (n=3/4) | 1.91 (n=2/4) | 3.42 (n=2/4) | 3.14 (n=2/4) | 1.47 (n=1/4) |
| centred linear-impulse drift vs truth | 0.167 (n=3/4) | 0.0611 (n=2/4) | 0.0928 (n=2/4) | 0.118 (n=2/4) | 0.0863 (n=1/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 4.45e-09 (n=3/4) | 6.65e-09 (n=2/4) | 5.55e-09 (n=2/4) | 7.17e-09 (n=2/4) | 1.54e-08 (n=1/4) |
| rollout diverged by this step (fraction of cases) | 0.25 | 0.50 | 0.50 | 0.50 | 0.75 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.028 [1.04] | 0.156 [4.18] | - [8.80] | 0.82 | 2.96 | - | 0.143 | 0.597 | - |
| leapfrog_N160_d2p000_g0p500 | val | 0.065 [0.77] | 0.474 [2.37] | 1.042 [4.81] | 0.99 | 1.47 | 2.14 | 0.646 | 1.067 | 1.204 |
| leapfrog_N320_d0p750_g1p000 | val | 0.025 [1.33] | - [4.91] | - [10.22] | 0.88 | - | - | 0.108 | - | - |
| leapfrog_N640_d0p750_g1p000 | val | 0.024 [1.33] | - [4.91] | - [10.21] | 0.88 | - | - | 0.115 | - | - |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.031 [0.71] | 0.144 [3.91] | 0.588 [8.68] | 0.87 | 1.20 | 3.10 | 0.159 | 0.670 | 1.065 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.023 [0.93] | 0.079 [4.00] | 0.319 [8.78] | 0.88 | 0.98 | 6.93 | 0.079 | 0.478 | 0.968 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.624 [1.09] | - [3.39] | - [6.88] | 4.51 | - | - | 1.077 | - | - |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.083 [0.72] | 0.363 [1.62] | - [3.34] | 1.38 | 2.66 | - | 0.636 | 1.042 | - |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | - [0.53] | - [1.89] | - [3.94] | - | - | - | - | - | - |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.024 [1.35] | 0.162 [4.59] | - [9.40] | 0.84 | 1.16 | - | 0.115 | 0.614 | - |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.090 [0.23] | 0.135 [0.78] | 0.216 [1.64] | 1.24 | 1.81 | 2.56 | 0.578 | 0.648 | 0.897 |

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
