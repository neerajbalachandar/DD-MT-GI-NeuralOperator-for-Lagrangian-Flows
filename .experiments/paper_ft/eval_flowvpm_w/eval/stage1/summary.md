# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/vortex_gino_full/best_operator.pt` (epoch 30), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 0.06368 | 0.05357 | 0.3416 |
| TF grid vorticity relL2 | 0.07914 | 0.05264 | 0.5804 |
| TF velocity error share: vortex region | 0.04814 | 0.03924 | 0.2478 |
| TF velocity error share: far field | 0.04039 | 0.03618 | 0.2305 |
| TF particle velocity relL2 | 0.03697 | 0.03107 | 0.1882 |
| TF particle velocity-gradient relL2 | 0.05251 | 0.0413 | 0.2152 |
| TF particle circulation-rate relL2 | 0.06833 | 0.07458 | 0.5063 |
| rollout steps completed | 180 | 180 | 180 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0343 | 0.0909 | 0.179 | 0.265 | 0.9 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.101 | 0.171 | 0.301 | 0.491 | 1.53 |
| ring centroid \|Δz\|  [length] | 0.0193 | 0.0961 | 0.125 | 0.165 | 0.471 |
| ring radius \|ΔR\|  [length] | 0.0191 | 0.0441 | 0.0803 | 0.161 | 0.492 |
| core-thickness ratio pred/true | 1.16 | 1.55 | 3.43 | 5.42 | 25.5 |
| core thickness, prediction  [length] | 0.0776 | 0.105 | 0.222 | 0.344 | 1.41 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0214 | 0.0477 | 0.139 | 0.209 | 1.21 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0173 | 0.0827 | 0.202 | 0.426 | 1.18 |
| rollout grid velocity relL2 | 0.195 | 0.507 | 0.646 | 0.876 | 1.13 |
| rollout grid vorticity relL2 | 0.432 | 2.88 | 4.63 | 6.66 | 5.9 |
| centred linear-impulse drift vs truth | 0.0177 | 0.0322 | 0.0833 | 0.21 | 0.628 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.0067 | 0.0229 | 0.0627 | 0.159 | 0.331 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0304 | 0.0604 | 0.121 | 0.292 | 0.555 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0974 | 0.14 | 0.211 | 0.429 | 1.14 |
| ring centroid \|Δz\|  [length] | 0.0184 | 0.0639 | 0.0895 | 0.274 | 0.527 |
| ring radius \|ΔR\|  [length] | 0.0118 | 0.0189 | 0.0364 | 0.0854 | 0.441 |
| core-thickness ratio pred/true | 1.07 | 1.35 | 2.2 | 4.28 | 15 |
| core thickness, prediction  [length] | 0.074 | 0.0918 | 0.133 | 0.251 | 0.783 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.0126 | 0.0293 | 0.0761 | 0.187 | 0.475 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.014 | 0.0644 | 0.171 | 0.313 | 0.551 |
| rollout grid velocity relL2 | 0.132 | 0.351 | 0.574 | 0.777 | 1.02 |
| rollout grid vorticity relL2 | 0.327 | 1.33 | 0.899 | 1.08 | 1.2 |
| centred linear-impulse drift vs truth | 0.0146 | 0.0242 | 0.0541 | 0.104 | 0.373 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00607 | 0.0215 | 0.0452 | 0.0552 | 0.143 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.241 | 0.508 | 0.783 | 1.06 | 1.62 |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.355 | 0.683 | 1.04 | 1.42 | 2.21 |
| ring centroid \|Δz\|  [length] | 0.294 | 0.541 | 0.766 | 1.04 | 1.89 |
| ring radius \|ΔR\|  [length] | 0.0336 | 0.0514 | 0.076 | 0.193 | 0.405 |
| core-thickness ratio pred/true | 2.07 | 3.91 | 6.24 | 8.93 | 14 |
| core thickness, prediction  [length] | 0.193 | 0.355 | 0.565 | 0.823 | 1.21 |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.108 | 0.214 | 0.341 | 0.47 | 0.71 |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.0694 | 0.208 | 0.323 | 0.37 | 0.423 |
| rollout grid velocity relL2 | 0.708 | 0.829 | 0.907 | 0.916 | 1.04 |
| rollout grid vorticity relL2 | 4.72 | 2.07 | 1.93 | 1.4 | 12.7 |
| centred linear-impulse drift vs truth | 0.0927 | 0.2 | 0.29 | 0.389 | 0.497 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.0753 | 0.121 | 0.116 | 0.108 | 0.142 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.030 [1.04] | 0.134 [4.18] | 0.536 [8.80] | 1.11 | 3.82 | 16.53 | 0.155 | 0.564 | 1.105 |
| leapfrog_N160_d2p000_g0p500 | val | 0.045 [0.77] | 0.160 [2.37] | 0.598 [4.81] | 1.21 | 2.59 | 10.18 | 0.313 | 0.555 | 1.106 |
| leapfrog_N320_d0p750_g1p000 | val | 0.032 [1.33] | 0.214 [4.91] | 1.222 [10.22] | 1.16 | 3.68 | 37.49 | 0.149 | 0.672 | 1.293 |
| leapfrog_N640_d0p750_g1p000 | val | 0.030 [1.33] | 0.206 [4.91] | 1.244 [10.21] | 1.16 | 3.62 | 37.86 | 0.162 | 0.792 | 1.008 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.033 [0.71] | 0.186 [3.91] | 0.686 [8.68] | 1.07 | 2.48 | 18.36 | 0.156 | 0.782 | 1.122 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.028 [0.93] | 0.056 [4.00] | 0.424 [8.78] | 1.07 | 1.92 | 11.58 | 0.109 | 0.365 | 0.925 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.694 [1.09] | 2.279 [3.39] | 4.576 [6.88] | 3.55 | 12.46 | 27.19 | 1.100 | 1.130 | 1.127 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.056 [0.72] | 0.263 [1.62] | 0.545 [3.34] | 1.34 | 3.07 | 7.95 | 0.424 | 0.922 | 1.298 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.149 [0.53] | 0.489 [1.89] | 1.282 [3.94] | 2.41 | 8.14 | 19.44 | 0.819 | 1.054 | 1.035 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.030 [1.35] | 0.135 [4.59] | 0.376 [9.40] | 1.07 | 1.72 | 14.47 | 0.148 | 0.532 | 1.043 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.065 [0.23] | 0.102 [0.78] | 0.097 [1.64] | 0.99 | 1.28 | 1.26 | 0.491 | 0.523 | 0.718 |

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
