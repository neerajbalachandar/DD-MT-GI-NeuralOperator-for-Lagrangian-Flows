# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/ablation_seed2_ft/best_model.pt` (epoch 6), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|
| TF grid velocity relL2 | 0.06064 | 0.04755 | 0.3482 |
| TF grid vorticity relL2 | 0.0747 | 0.04736 | 0.6412 |
| TF velocity error share: vortex region | 0.04461 | 0.03311 | 0.2453 |
| TF velocity error share: far field | 0.03959 | 0.03383 | 0.2417 |
| TF particle velocity relL2 | 0.0291 | 0.02653 | 0.2012 |
| TF particle velocity-gradient relL2 | 0.03693 | 0.02607 | 0.2034 |
| TF particle circulation-rate relL2 | 0.05704 | 0.06403 | 0.5366 |
| rollout steps completed | 180 | 180 | 180 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0357 | 0.13 | 0.184 | 0.251 | 0.496 |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0949 | 0.194 | 0.374 | 0.453 | 0.843 |
| ring centroid \|Δz\|  [length] | 0.0364 | 0.108 | 0.279 | 0.269 | 0.625 |
| ring radius \|ΔR\|  [length] | 0.0117 | 0.0731 | 0.169 | 0.205 | 0.222 |
| core-thickness ratio pred/true | 0.916 | 1.19 | 2.44 | 3.68 | 10 |
| core thickness, prediction  [length] | 0.0616 | 0.0796 | 0.158 | 0.228 | 0.554 |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.0121 | 0.0421 | 0.0894 | 0.136 | 0.282 |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0165 | 0.121 | 0.139 | 0.168 | 0.302 |
| rollout grid velocity relL2 | 0.265 | 0.615 | 0.632 | 0.742 | 0.966 |
| rollout grid vorticity relL2 | 0.604 | 2.26 | 6.56 | 10 | 46.8 |
| centred linear-impulse drift vs truth | 0.0226 | 0.0499 | 0.12 | 0.219 | 0.39 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 5.5e-09 | 4.77e-09 | 6.2e-09 | 8.06e-09 | 2.07e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0344 | 0.153 | 0.117 | 0.257 | 0.549 |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0987 | 0.21 | 0.185 | 0.332 | 0.929 |
| ring centroid \|Δz\|  [length] | 0.036 | 0.178 | 0.097 | 0.22 | 0.646 |
| ring radius \|ΔR\|  [length] | 0.0192 | 0.0259 | 0.062 | 0.0784 | 0.117 |
| core-thickness ratio pred/true | 0.839 | 0.775 | 1.58 | 2.67 | 10.3 |
| core thickness, prediction  [length] | 0.058 | 0.054 | 0.0979 | 0.164 | 0.508 |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.00883 | 0.019 | 0.0615 | 0.115 | 0.364 |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.00928 | 0.026 | 0.0972 | 0.16 | 0.363 |
| rollout grid velocity relL2 | 0.211 | 0.478 | 0.606 | 0.631 | 0.878 |
| rollout grid vorticity relL2 | 0.482 | 2.13 | 1.4 | 0.994 | 1.09 |
| centred linear-impulse drift vs truth | 0.0125 | 0.034 | 0.0715 | 0.0918 | 0.265 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 7.18e-09 | 9.96e-09 | 9.46e-09 | 9.27e-09 | 1.64e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.274 | 0.599 | 0.839 | 1.06 | 1.59 |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.386 | 0.773 | 1.08 | 1.39 | 2.1 |
| ring centroid \|Δz\|  [length] | 0.375 | 0.789 | 1.11 | 1.43 | 2.13 |
| ring radius \|ΔR\|  [length] | 0.0452 | 0.0843 | 0.0897 | 0.103 | 0.229 |
| core-thickness ratio pred/true | 1.74 | 3.04 | 4.51 | 6.13 | 9.96 |
| core thickness, prediction  [length] | 0.145 | 0.243 | 0.349 | 0.459 | 0.678 |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0747 | 0.143 | 0.218 | 0.294 | 0.391 |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.0667 | 0.0903 | 0.12 | 0.179 | 0.265 |
| rollout grid velocity relL2 | 0.756 | 0.944 | 0.912 | 0.91 | 0.954 |
| rollout grid vorticity relL2 | 5.88 | 1.52 | 2.26 | 1.59 | 15 |
| centred linear-impulse drift vs truth | 0.182 | 0.313 | 0.31 | 0.355 | 0.396 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 6.21e-09 | 1.1e-08 | 1.45e-08 | 1.47e-08 | 2.35e-08 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.028 [1.04] | 0.156 [4.18] | 0.397 [8.80] | 0.88 | 2.74 | 8.06 | 0.150 | 0.613 | 0.838 |
| leapfrog_N160_d2p000_g0p500 | val | 0.063 [0.77] | 0.296 [2.37] | 0.666 [4.81] | 0.90 | 1.43 | 5.94 | 0.642 | 0.644 | 1.089 |
| leapfrog_N320_d0p750_g1p000 | val | 0.026 [1.33] | 0.147 [4.91] | 0.447 [10.22] | 0.94 | 2.78 | 11.03 | 0.120 | 0.555 | 0.950 |
| leapfrog_N640_d0p750_g1p000 | val | 0.025 [1.33] | 0.137 [4.91] | 0.476 [10.21] | 0.94 | 2.80 | 15.05 | 0.148 | 0.717 | 0.987 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.037 [0.71] | 0.167 [3.91] | 0.665 [8.68] | 0.82 | 1.82 | 10.79 | 0.198 | 0.768 | 0.874 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.031 [0.93] | 0.067 [4.00] | 0.433 [8.78] | 0.86 | 1.34 | 9.85 | 0.223 | 0.444 | 0.882 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.742 [1.09] | 2.265 [3.39] | 4.660 [6.88] | 3.76 | 11.89 | 25.91 | 0.967 | 1.051 | 1.066 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.074 [0.72] | 0.255 [1.62] | 0.245 [3.34] | 1.12 | 2.01 | 6.81 | 0.683 | 0.953 | 0.775 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.213 [0.53] | 0.714 [1.89] | 1.262 [3.94] | 1.10 | 2.84 | 5.55 | 0.876 | 1.059 | 1.059 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.026 [1.35] | 0.230 [4.59] | 0.294 [9.40] | 0.88 | 1.54 | 5.00 | 0.123 | 0.628 | 0.880 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.066 [0.23] | 0.122 [0.78] | 0.178 [1.64] | 0.98 | 1.29 | 1.57 | 0.497 | 0.584 | 0.915 |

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
