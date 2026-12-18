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
| rollout steps completed | 71.5 | 72.5 | 85.5 |

## Rollout metrics at increasing horizons (group means)

Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for completeness; errors grow with the horizon.

### (a) validation cases  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.034 | 0.175 | - (n=0/4) | - (n=0/4) | - (n=0/4) |
| persistence baseline: set distance / R0 | 1.12 | 2.59 | 4.09 | 5.55 | 8.51 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0864 | 0.278 | - (n=0/4) | - (n=0/4) | - (n=0/4) |
| ring centroid \|Δz\|  [length] | 0.0258 | 0.0997 | - (n=0/4) | - (n=0/4) | - (n=0/4) |
| ring radius \|ΔR\|  [length] | 0.00987 | 0.118 | - (n=0/4) | - (n=0/4) | - (n=0/4) |
| core-thickness ratio pred/true | 1.06 | 3.17 | - (n=0/4) | - (n=0/4) | - (n=0/4) |
| core thickness, prediction  [length] | 0.0716 | 0.214 | - (n=0/4) | - (n=0/4) | - (n=0/4) |
| core thickness, truth  [length] | 0.0671 | 0.0678 | 0.0654 | 0.064 | 0.057 |
| ring asymmetry, prediction  [length] | 0.02 | 0.134 | - (n=0/4) | - (n=0/4) | - (n=0/4) |
| ring asymmetry, truth  [length] | 2.03e-05 | 2.59e-05 | 0.00014 | 9.28e-05 | 0.000111 |
| ring axis offset, prediction  [length] | 0.0227 | 0.186 | - (n=0/4) | - (n=0/4) | - (n=0/4) |
| rollout grid velocity relL2 | 0.241 | 0.717 | - (n=0/4) | - (n=0/4) | - (n=0/4) |
| rollout grid vorticity relL2 | 0.484 | 2.93 | - (n=0/4) | - (n=0/4) | - (n=0/4) |
| centred linear-impulse drift vs truth | 0.0239 | 0.0936 | - (n=0/4) | - (n=0/4) | - (n=0/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 6.77e-09 | 5.01e-09 | - (n=0/4) | - (n=0/4) | - (n=0/4) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 |

### (b) in-regime test cases (leapfrog_N160_d1p500_g1p000, leapfrog_N320_d1p250_g1p000)  (2 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.0299 | 0.104 | - (n=0/2) | - (n=0/2) | - (n=0/2) |
| persistence baseline: set distance / R0 | 0.82 | 2.62 | 3.96 | 5.53 | 8.73 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.0887 | 0.201 | - (n=0/2) | - (n=0/2) | - (n=0/2) |
| ring centroid \|Δz\|  [length] | 0.0177 | 0.0664 | - (n=0/2) | - (n=0/2) | - (n=0/2) |
| ring radius \|ΔR\|  [length] | 0.0122 | 0.0692 | - (n=0/2) | - (n=0/2) | - (n=0/2) |
| core-thickness ratio pred/true | 1.05 | 2.22 | - (n=0/2) | - (n=0/2) | - (n=0/2) |
| core thickness, prediction  [length] | 0.0731 | 0.165 | - (n=0/2) | - (n=0/2) | - (n=0/2) |
| core thickness, truth  [length] | 0.0689 | 0.0698 | 0.0623 | 0.0607 | 0.05 |
| ring asymmetry, prediction  [length] | 0.0197 | 0.09 | - (n=0/2) | - (n=0/2) | - (n=0/2) |
| ring asymmetry, truth  [length] | 4.8e-05 | 5.8e-05 | 0.000139 | 0.000155 | 0.000127 |
| ring axis offset, prediction  [length] | 0.009 | 0.0664 | - (n=0/2) | - (n=0/2) | - (n=0/2) |
| rollout grid velocity relL2 | 0.143 | 0.488 | - (n=0/2) | - (n=0/2) | - (n=0/2) |
| rollout grid vorticity relL2 | 0.348 | 1.18 | - (n=0/2) | - (n=0/2) | - (n=0/2) |
| centred linear-impulse drift vs truth | 0.00735 | 0.0609 | - (n=0/2) | - (n=0/2) | - (n=0/2) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 1.91e-09 | 6.37e-09 | - (n=0/2) | - (n=0/2) | - (n=0/2) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 |

### (c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)  (4 cases)

| metric | step 30 | step 60 | step 90 | step 120 | step 180 |
|---|---|---|---|---|---|
| set distance / R0 | 0.25 | 0.584 (n=3/4) | 0.15 (n=1/4) | 0.225 (n=1/4) | - (n=0/4) |
| persistence baseline: set distance / R0 | 0.64 | 1.19 | 1.92 | 2.59 | 3.95 |
| particle-identity error / R0 (includes intra-core orbital phase) | 0.351 | 0.769 (n=3/4) | 0.231 (n=1/4) | 0.327 (n=1/4) | - (n=0/4) |
| ring centroid \|Δz\|  [length] | 0.339 | 0.689 (n=3/4) | 0.136 (n=1/4) | 0.225 (n=1/4) | - (n=0/4) |
| ring radius \|ΔR\|  [length] | 0.026 | 0.0905 (n=3/4) | 0.0101 (n=1/4) | 0.00224 (n=1/4) | - (n=0/4) |
| core-thickness ratio pred/true | 1.68 | 5.11 (n=3/4) | 2.46 (n=1/4) | 2.84 (n=1/4) | - (n=0/4) |
| core thickness, prediction  [length] | 0.14 | 0.347 (n=3/4) | 0.219 (n=1/4) | 0.23 (n=1/4) | - (n=0/4) |
| core thickness, truth  [length] | 0.0945 | 0.0932 | 0.0899 | 0.0874 | 0.0843 |
| ring asymmetry, prediction  [length] | 0.0756 | 0.232 (n=3/4) | 0.126 (n=1/4) | 0.133 (n=1/4) | - (n=0/4) |
| ring asymmetry, truth  [length] | 0.0133 | 0.0133 | 0.0107 | 0.00831 | 0.00828 |
| ring axis offset, prediction  [length] | 0.0516 | 0.0915 (n=3/4) | 0.0624 (n=1/4) | 0.087 (n=1/4) | - (n=0/4) |
| rollout grid velocity relL2 | 0.759 | 0.89 (n=3/4) | 0.734 (n=1/4) | 0.888 (n=1/4) | - (n=0/4) |
| rollout grid vorticity relL2 | 3.62 | 2.25 (n=3/4) | 6.81 (n=1/4) | 1.72 (n=1/4) | - (n=0/4) |
| centred linear-impulse drift vs truth | 0.235 | 0.504 (n=3/4) | 0.151 (n=1/4) | 0.145 (n=1/4) | - (n=0/4) |
| net circulation \|ΣΓ\|/Σ\|Γ\|, prediction | 8.06e-09 | 8.96e-09 (n=3/4) | 6.84e-09 (n=1/4) | 4.46e-09 (n=1/4) | - (n=0/4) |
| rollout diverged by this step (fraction of cases) | 0.00 | 0.25 | 0.75 | 0.75 | 1.00 |

Not evaluated in this run: (0) training cases.

## Per case: key rollout metrics at steps 30/90/180

SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, u = rollout grid velocity relL2.

| case | group | SD@30 | SD@90 | SD@180 | core@30 | core@90 | core@180 | u@30 | u@90 | u@180 |
|---|---|---|---|---|---|---|---|---|---|---|
| leapfrog_N160_d0p750_g0p750 | val | 0.027 [1.04] | - [4.18] | - [8.80] | 1.04 | - | - | 0.132 | - | - |
| leapfrog_N160_d2p000_g0p500 | val | 0.054 [0.77] | - [2.37] | - [4.81] | 1.09 | - | - | 0.550 | - | - |
| leapfrog_N320_d0p750_g1p000 | val | 0.028 [1.33] | - [4.91] | - [10.22] | 1.07 | - | - | 0.141 | - | - |
| leapfrog_N640_d0p750_g1p000 | val | 0.026 [1.33] | - [4.91] | - [10.21] | 1.06 | - | - | 0.140 | - | - |
| leapfrog_N160_d1p500_g1p000 | in-reg | 0.033 [0.71] | - [3.91] | - [8.68] | 1.05 | - | - | 0.157 | - | - |
| leapfrog_N320_d1p250_g1p000 | in-reg | 0.027 [0.93] | - [4.00] | - [8.78] | 1.05 | - | - | 0.129 | - | - |
| test_outside_regime__free_pair_N320_sep5p000_gm1p000 | OOR | 0.671 [1.09] | - [3.39] | - [6.88] | 3.60 | - | - | 1.076 | - | - |
| test_outside_regime__leapfrog_N320_d2p500_g0p250 | OOR | 0.065 [0.72] | - [1.62] | - [3.34] | 1.26 | - | - | 0.618 | - | - |
| test_outside_regime__toroidal_R1p500_g20p000_dx0p500 | OOR | 0.211 [0.53] | - [1.89] | - [3.94] | 1.15 | - | - | 0.906 | - | - |
| test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000 | seenIC | 0.026 [1.35] | - [4.59] | - [9.40] | 0.97 | - | - | 0.116 | - | - |
| test_temporal_sr__perturbed_N320_amp0p100_mode3 | OOR | 0.053 [0.23] | 0.150 [0.78] | - [1.64] | 0.70 | 2.46 | - | 0.436 | 0.734 | - |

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
