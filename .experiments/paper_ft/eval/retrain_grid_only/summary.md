# VortexGINO evaluation: overall summary

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/.experiments/checkpoints/ablation_grid_only/best_model.pt` (epoch 79), integrator rk4 with 2 substeps per saved interval

TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame 0 using only the model's own predictions. Group means over the cases of each group (finite values only; '(n=a/b)' when only a of the b cases contribute).

## Teacher-forced field reconstruction (group means)

| metric | (0) training cases | (a) validation cases | (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000) | (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*) |
|---|---|---|---|---|
| TF grid velocity relL2 | 0.03287 | 0.04649 | 0.03672 | 0.351 |
| TF grid vorticity relL2 | 0.0446 | 0.04968 | 0.03611 | 0.5363 |
| TF velocity error share: vortex region | 0.02684 | 0.03775 | 0.0293 | 0.303 |
| TF velocity error share: far field | 0.01871 | 0.02645 | 0.02188 | 0.164 |
| TF particle velocity relL2 | 0.0484 | 0.05006 | 0.04471 | 0.2764 |
| TF particle velocity-gradient relL2 | 0.2004 | 0.2058 | 0.2016 | 0.2855 |
| TF particle circulation-rate relL2 | 1.007 | 1.004 | 1.003 | 1.004 |
| rollout steps completed | 1 | 1 | 1 | 1 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (0) training cases  (8 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.00333 | 0.00333 | 0.00333 | 0.00333 | 0.00333 |
| persistence baseline: set distance / R0 | 0.0298 | 0.0298 | 0.0298 | 0.0298 | 0.0298 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.00333 | 0.00333 | 0.00333 | 0.00333 | 0.00333 |
| ring centroid \|Δz\|  [length] | 0.00305 | 0.00305 | 0.00305 | 0.00305 | 0.00305 |
| ring radius \|ΔR\|  [length] | 0.000719 | 0.000719 | 0.000719 | 0.000719 | 0.000719 |
| core-thickness ratio pred/true | 1 | 1 | 1 | 1 | 1 |
| core thickness, prediction  [length] | 0.0683 | 0.0683 | 0.0683 | 0.0683 | 0.0683 |
| core thickness, truth  [length] | 0.068 | 0.068 | 0.068 | 0.068 | 0.068 |
| ring asymmetry, prediction  [length] | 0.00134 | 0.00134 | 0.00134 | 0.00134 | 0.00134 |
| ring asymmetry, truth  [length] | 1.97e-06 | 1.97e-06 | 1.97e-06 | 1.97e-06 | 1.97e-06 |
| ring axis offset, prediction  [length] | 0.00233 | 0.00233 | 0.00233 | 0.00233 | 0.00233 |
| rollout grid velocity relL2 | 0.0404 | 0.0404 | 0.0404 | 0.0404 | 0.0404 |
| rollout grid vorticity relL2 | 0.0614 | 0.0614 | 0.0614 | 0.0614 | 0.0614 |
| centred linear-impulse drift vs truth | 0.0013 | 0.0013 | 0.0013 | 0.0013 | 0.0013 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00457 | 0.00457 | 0.00457 | 0.00457 | 0.00457 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.00403 | 0.00403 | 0.00403 | 0.00403 | 0.00403 |
| persistence baseline: set distance / R0 | 0.0303 | 0.0303 | 0.0303 | 0.0303 | 0.0303 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.00403 | 0.00403 | 0.00403 | 0.00403 | 0.00403 |
| ring centroid \|Δz\|  [length] | 0.00339 | 0.00339 | 0.00339 | 0.00339 | 0.00339 |
| ring radius \|ΔR\|  [length] | 0.00186 | 0.00186 | 0.00186 | 0.00186 | 0.00186 |
| core-thickness ratio pred/true | 1.01 | 1.01 | 1.01 | 1.01 | 1.01 |
| core thickness, prediction  [length] | 0.0685 | 0.0685 | 0.0685 | 0.0685 | 0.0685 |
| core thickness, truth  [length] | 0.0681 | 0.0681 | 0.0681 | 0.0681 | 0.0681 |
| ring asymmetry, prediction  [length] | 0.0016 | 0.0016 | 0.0016 | 0.0016 | 0.0016 |
| ring asymmetry, truth  [length] | 1.84e-06 | 1.84e-06 | 1.84e-06 | 1.84e-06 | 1.84e-06 |
| ring axis offset, prediction  [length] | 0.0025 | 0.0025 | 0.0025 | 0.0025 | 0.0025 |
| rollout grid velocity relL2 | 0.0553 | 0.0553 | 0.0553 | 0.0553 | 0.0553 |
| rollout grid vorticity relL2 | 0.0757 | 0.0757 | 0.0757 | 0.0757 | 0.0757 |
| centred linear-impulse drift vs truth | 0.00153 | 0.00153 | 0.00153 | 0.00153 | 0.00153 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.0063 | 0.0063 | 0.0063 | 0.0063 | 0.0063 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.00367 | 0.00367 | 0.00367 | 0.00367 | 0.00367 |
| persistence baseline: set distance / R0 | 0.0302 | 0.0302 | 0.0302 | 0.0302 | 0.0302 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.00367 | 0.00367 | 0.00367 | 0.00367 | 0.00367 |
| ring centroid \|Δz\|  [length] | 0.00394 | 0.00394 | 0.00394 | 0.00394 | 0.00394 |
| ring radius \|ΔR\|  [length] | 0.000625 | 0.000625 | 0.000625 | 0.000625 | 0.000625 |
| core-thickness ratio pred/true | 1 | 1 | 1 | 1 | 1 |
| core thickness, prediction  [length] | 0.0683 | 0.0683 | 0.0683 | 0.0683 | 0.0683 |
| core thickness, truth  [length] | 0.068 | 0.068 | 0.068 | 0.068 | 0.068 |
| ring asymmetry, prediction  [length] | 0.00152 | 0.00152 | 0.00152 | 0.00152 | 0.00152 |
| ring asymmetry, truth  [length] | 1.5e-06 | 1.5e-06 | 1.5e-06 | 1.5e-06 | 1.5e-06 |
| ring axis offset, prediction  [length] | 0.00223 | 0.00223 | 0.00223 | 0.00223 | 0.00223 |
| rollout grid velocity relL2 | 0.0423 | 0.0423 | 0.0423 | 0.0423 | 0.0423 |
| rollout grid vorticity relL2 | 0.0753 | 0.0753 | 0.0753 | 0.0753 | 0.0753 |
| centred linear-impulse drift vs truth | 0.00126 | 0.00126 | 0.00126 | 0.00126 | 0.00126 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00504 | 0.00504 | 0.00504 | 0.00504 | 0.00504 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0143 | 0.0143 | 0.0143 | 0.0143 | 0.0143 |
| persistence baseline: set distance / R0 | 0.024 | 0.024 | 0.024 | 0.024 | 0.024 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0171 | 0.0171 | 0.0171 | 0.0171 | 0.0171 |
| ring centroid \|Δz\|  [length] | 0.0129 | 0.0129 | 0.0129 | 0.0129 | 0.0129 |
| ring radius \|ΔR\|  [length] | 0.00202 | 0.00202 | 0.00202 | 0.00202 | 0.00202 |
| core-thickness ratio pred/true | 1.01 | 1.01 | 1.01 | 1.01 | 1.01 |
| core thickness, prediction  [length] | 0.096 | 0.096 | 0.096 | 0.096 | 0.096 |
| core thickness, truth  [length] | 0.0948 | 0.0948 | 0.0948 | 0.0948 | 0.0948 |
| ring asymmetry, prediction  [length] | 0.016 | 0.016 | 0.016 | 0.016 | 0.016 |
| ring asymmetry, truth  [length] | 0.0125 | 0.0125 | 0.0125 | 0.0125 | 0.0125 |
| ring axis offset, prediction  [length] | 0.00346 | 0.00346 | 0.00346 | 0.00346 | 0.00346 |
| rollout grid velocity relL2 | 0.362 | 0.362 | 0.362 | 0.362 | 0.362 |
| rollout grid vorticity relL2 | 0.41 | 0.41 | 0.41 | 0.41 | 0.41 |
| centred linear-impulse drift vs truth | 0.00523 | 0.00523 | 0.00523 | 0.00523 | 0.00523 |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 0.00557 | 0.00557 | 0.00557 | 0.00557 | 0.00557 |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| isolated_N320_g20p000_sigma0p080 | train | 0.004 [0.03] | 0.004 [0.03] | 0.004 [0.03] | 1.01 | 1.01 | 1.01 | 0.028 | 0.028 | 0.028 |
| leapfrog_N160_d0p750_g0p500 | train | 0.003 [0.03] | 0.003 [0.03] | 0.003 [0.03] | 1.00 | 1.00 | 1.00 | 0.049 | 0.049 | 0.049 |
| leapfrog_N160_d1p000_g0p750 | train | 0.004 [0.03] | 0.004 [0.03] | 0.004 [0.03] | 1.00 | 1.00 | 1.00 | 0.048 | 0.048 | 0.048 |
| leapfrog_N160_d2p000_g1p000 | train | 0.003 [0.03] | 0.003 [0.03] | 0.003 [0.03] | 1.00 | 1.00 | 1.00 | 0.041 | 0.041 | 0.041 |
| leapfrog_N320_d0p750_g0p750 | train | 0.004 [0.03] | 0.004 [0.03] | 0.004 [0.03] | 1.01 | 1.01 | 1.01 | 0.044 | 0.044 | 0.044 |
| leapfrog_N320_d1p000_g0p500 | train | 0.003 [0.03] | 0.003 [0.03] | 0.003 [0.03] | 1.01 | 1.01 | 1.01 | 0.039 | 0.039 | 0.039 |
| leapfrog_N320_d1p000_g1p000 | train | 0.004 [0.03] | 0.004 [0.03] | 0.004 [0.03] | 1.00 | 1.00 | 1.00 | 0.039 | 0.039 | 0.039 |
| leapfrog_N320_d1p250_g0p750 | train | 0.003 [0.03] | 0.003 [0.03] | 0.003 [0.03] | 1.00 | 1.00 | 1.00 | 0.035 | 0.035 | 0.035 |
| leapfrog_N160_d0p750_g0p750 | val | 0.004 [0.03] | 0.004 [0.03] | 0.004 [0.03] | 1.01 | 1.01 | 1.01 | 0.043 | 0.043 | 0.043 |
| leapfrog_N160_d2p000_g0p500 | val | 0.004 [0.02] | 0.004 [0.02] | 0.004 [0.02] | 1.00 | 1.00 | 1.00 | 0.077 | 0.077 | 0.077 |
| leapfrog_N320_d0p750_g1p000 | val | 0.004 [0.03] | 0.004 [0.03] | 0.004 [0.03] | 1.01 | 1.01 | 1.01 | 0.053 | 0.053 | 0.053 |
| leapfrog_N640_d0p750_g1p000 | val | 0.004 [0.03] | 0.004 [0.03] | 0.004 [0.03] | 1.01 | 1.01 | 1.01 | 0.047 | 0.047 | 0.047 |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.004 [0.03] | 0.004 [0.03] | 0.004 [0.03] | 1.00 | 1.00 | 1.00 | 0.047 | 0.047 | 0.047 |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.004 [0.03] | 0.004 [0.03] | 0.004 [0.03] | 1.01 | 1.01 | 1.01 | 0.037 | 0.037 | 0.037 |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.023 [0.03] | 0.023 [0.03] | 0.023 [0.03] | 1.03 | 1.03 | 1.03 | 0.814 | 0.814 | 0.814 |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.007 [0.02] | 0.007 [0.02] | 0.007 [0.02] | 1.00 | 1.00 | 1.00 | 0.144 | 0.144 | 0.144 |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.023 [0.02] | 0.023 [0.02] | 0.023 [0.02] | 1.02 | 1.02 | 1.02 | 0.342 | 0.342 | 0.342 |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.004 [0.03] | 0.004 [0.03] | 0.004 [0.03] | 1.00 | 1.00 | 1.00 | 0.042 | 0.042 | 0.042 |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.004 [0.02] | 0.004 [0.02] | 0.004 [0.02] | 1.00 | 1.00 | 1.00 | 0.147 | 0.147 | 0.147 |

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
