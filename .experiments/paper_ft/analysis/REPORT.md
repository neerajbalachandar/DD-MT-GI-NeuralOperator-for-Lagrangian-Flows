# MT-GINO paper revision: report on items 1-8

Paper model throughout: **FT** = `.experiments/checkpoints/vortex_gino_finetune/best_model.pt` (stage 3).
Every number below is also in `.experiments/paper_ft/tables/numbers.md` ("Analysis" section), with the
script and file it comes from. Hardware: dysco-navier = RTX 2000 Ada 16 GB + i5-12400 (12 threads);
dysco-euler = RTX 5070 Ti 16 GB + Ryzen 9 9900X.

Status 2026-12-18: complete. All evaluations, figures and tables were regenerated against the exact grid vorticity
(logs: `analysis/chain_reeval_r9.log` on navier, `analysis/chain_euler_split.log` on euler, `analysis/chain_post_r9.log`).

---------------------------------------------------------------------------------------------------------

## 0. Where everything is

| What | Path |
|---|---|
| Paper scripts (all new code) | `scripts/paper_ft/` |
| Driver for every run | `scripts/paper_ft/run_paper_ft.sh` (stages M0 R1 R2 R3 S3 R4ft R9 MEM R5 R6 R6fmm R7 tables figures) |
| Paper model / stage-2 model | `.experiments/checkpoints/vortex_gino_finetune/`, `.experiments/checkpoints/vortex_gino_full/` |
| Seeds and retrained ablations | `.experiments/checkpoints/ablation_*` (stage 1-2) and `ablation_*_ft` (stage 3) |
| Single-task ablations (item 3) | `.experiments/checkpoints/ablation_grid_only`, `ablation_particle_only`, `ablation_particle_only_ft` |
| Evaluations (exact-W targets) | `.experiments/paper_ft/eval/` (`all`, `stage1`, `stages12`, `stages12_proj`, `retrain_*`, `exact_sub{2,4,8}`, `no_residual`, `no_relaxation`, `substeps{1,4}`, `impulse`) |
| Evaluations with the old FLOWVPM W (archived, not used) | `.experiments/paper_ft/eval_flowvpm_w/` (README inside) |
| Model choice (S2CK vs FT) | `.experiments/paper_ft/model_choice/`, `model_choice.md` |
| Measurements | `.experiments/paper_ft/measurements/` (`timing.json`, `timing_fmm.json`, `windows.json`, `latents/`, `core_rotation.json`) |
| Analyses (items 1-8) | `.experiments/paper_ft/analysis/*.json`, this report |
| Figures (PDF + PNG) | `.experiments/paper_ft/figures/` |
| Tables + numbers | `.experiments/paper_ft/tables/` (`tab_tf_all.tex`, `tab_rollout_all.tex`, `tab_ablation.tex`, `tab_defects.tex`, `numbers.md`) |
| Wall times of every run | `.experiments/paper_ft/wall_times.log` |
| Older pipeline (S2CK as paper model, stale) | `.experiments/paper/`, `scripts/paper/`; kept, not deleted, not used |

---------------------------------------------------------------------------------------------------------

## 1. Item 1: target integrity — **STOP hit, fixed**

`scripts/paper_ft/check_targets.py` -> `analysis/targets.json` (frames 10, 90, 170 of all 19 cases).

| Check | Result | Paper says |
|---|---|---|
| a. stored grid vorticity W vs exact | min 0.54 %, median 1.6 %, **max 19 %** (S1 f10; V3 f90 17 %); > 1 % on 13 of 19 cases | (exact) |
| b. FLOWVPM grid velocity vs exact, 32^3 | min 0.29 % (O3), median 2.7 %, max 5.4 % | 1.4-5 % |
| b. same, G1 (64^3) | 23.0 % | 23 % |
| c. stored particle gradient vs direct | min 0.0006 %, **median 0.11 %, max 0.41 %** | within 0.03 % |
| d. saved interval Δt* = 10·dt_mean | 0.1295 all pairs; T8 0.0647; O3 0.0971; O4 0.0324 | matches the table |

Cause of (a): the stored W came from FLOWVPM probe particles; a spurious vorticity of 1-2 % of the peak sits at
nodes 6-120 σ from every particle. The check itself was validated (stored U matches recomputed U to 6e-8).

Decision (yours): fix the targets and re-evaluate. Done:
- `scripts/paper_ft/fix_grid_vorticity.py` rewrote `grid_vorticity` in all 19 archives with the closed-form exact
  vorticity (checked against the curl of the exact Jacobian first); the original is kept as
  `grid_vorticity_flowvpm`, the per-frame difference as `exact_grid_vorticity_vs_flowvpm_rel_l2`. Pooled change
  0.26-1.44 % on the 32^3 cases, 3.4 % on G1.
- All evaluations that report E(ω) were re-run against the exact W (chain stages M0, R1, R3, R4ft, then R2 and the
  five inference-time R3 rows, which the first pass had skipped because their old outputs still existed); the old ones
  are archived in `eval_flowvpm_w/`. The trained models are unchanged — **the paper must say that training used the
  FLOWVPM vorticity** and the evaluation uses the exact one.
- Effect on FT E(ω) (`vorticity_target_effect.py`, every 10th frame): training 0.0558 -> 0.0560, in-regime
  0.0688 -> 0.0714 (V4 0.145 -> 0.173, S1 0.062 -> 0.050).

## 2. Item 2: stretching conditioning

`stretching_conditioning.py` -> `analysis/stretching_conditioning.json` (V1-V4, S1, S2, every 10th frame).
- κ_s: **median 27.7**, p10 13.1, p90 101 (n = 285,120 particles). Paper says "about 33".
- Teacher-forced, in-regime mean: E((∇u_θ)ᵀΓ/|Γ|) = **0.242**, E(∇u_θ) = 0.0339, E(s_θ) = 0.0560.
  The ratio 0.242/0.034 ≈ 7 is consistent with κ amplifying the gradient error. The sentence that the
  stretching error is "larger than the stretching itself" is **not supported** (24 %); soften it.

## 3. Item 3: single-task ablations — **joint training does not beat single-task training**

- Particle-only: grid_u = grid_w = 0, stages 1-2 then stage 3; checkpoint score without val_grid_u
  (`score_exclude`, new, default off).
- Grid-only: stages 1-2 with particle_u = particle_J = gamma_rate = step_x = step_gamma = 0, dynamics probability 0,
  `operator_epochs = 80` (all 80 epochs in the operator phase, same epoch count), score without the particle terms;
  no stage 3; teacher-forced grid errors only (row kind `^` in tab:ablation shows only the grid columns).
- Rows added to tab:ablation; wall times in `wall_times.log` / numbers.md.
- The two single-task models were trained **after** the target fix, i.e. against the exact grid vorticity, whereas FT
  and the other ablations were trained against the FLOWVPM W. The change in W is 0.3-1.4 % (pooled), small next to
  the grid errors being compared, but say so in the caption or footnote (tab:ablation's caption already does).

Results (means over V1-V4, S1, S2; tab:ablation and numbers.md "Item 3"):

| | grid E(u) | grid E(ω) | particle E(∇u) | div. | D_90 | e_ring(10) | VPT_0.1 |
|---|---|---|---|---|---|---|---|
| MT-GINO (FT) | 0.0550 | 0.0714 | 0.0339 | 0/6 | 0.125 | 0.134 | 9.3 |
| MT-GINO, 3 seeds | 0.056 ± 0.0005 | 0.070 ± 0.001 | 0.034 ± 0.0004 | 0/18 | 0.16 ± 0.02 | 0.18 ± 0.05 | 8.5 ± 0.6 |
| S2CK (stages 1-2) | 0.0535 | 0.0744 | 0.0351 | 0/6 | 0.140 | 0.112 | 10.4 |
| **grid-only** (stages 1-2) | **0.0432** | **0.0452** | -- | -- | -- | -- | -- |
| **particle-only** (stages 1-3) | -- | -- | **0.0269** | 0/6 | 0.160 | 0.145 | 9.6 |

- **Grid:** the grid-only model is better on every in-regime case: E(u) −16 % to −27 % (mean −22 %) against FT, and
  E(ω) 0.045 vs 0.071. The E(u) gain cannot come from the vorticity-target change (u targets were not touched). On the
  training + out-of-regime cases the two are level (E(u) 0.131 vs 0.135).
- **Particles:** the particle-only model has a lower teacher-forced gradient error (0.027 vs 0.034, 3-seed s.d. 0.0004)
  and its rollouts are within the 3-seed spread of MT-GINO (D_90 0.160 vs 0.16 ± 0.02; VPT 9.6 vs 8.5 ± 0.6).
- **Conclusion for the paper:** with this data and budget, sharing the latent space costs grid accuracy and does not
  improve the dynamics. The advantage of MT-GINO is one network and one forward pass for both outputs, not accuracy.
  Caveats: one seed per single-task model; grid-only spent all 80 epochs on the grid losses (same total epochs).
- Training times (navier, RTX 2000 Ada): grid-only 6,098 s (1.7 h); particle-only stages 1-2 21,705 s (6.0 h);
  particle-only stage 3 8,435 s (2.3 h). navier is ~3.6× slower per epoch than the 5070 Ti (operator epoch 69 s vs
  19 s), so these are not comparable with the 1.56 h / 2.62 h of the paper model.

## 4. Item 4: learned Green's function

`greens_function.py` -> `analysis/greens_function.json`, `figures/fig_greens.pdf`.
- **Deviation:** `torch.func.jvp` is impossible (PyTorch has no forward-mode AD for `grid_sampler_3d`). G is computed
  with central finite differences in Γ_p, with the whole model in float64 (complex FNO weights cast to complex128).
  Step h = 1e-2|Γ_p| vs h/10 agree to 1e-4; the exact formula q_σ(r)[r]× vs finite differences of the exact
  velocity: 1e-10. The frame centre's dependence on Γ_p is included.
- 8 states × 64 particles × 24 ρ × 26 directions = 314,120 queries inside the box.

| | ρ < r_c/σ = 3 | ρ ≥ 3 |
|---|---|---|
| skew defect ‖sym G‖/‖G‖ (median) | 0.198 | 0.758 |
| radial profile learned / exact (median) | 0.962 | 0.189 |
| transverse part ‖a⊥‖/‖a‖ | 0.080 | 0.489 |
| state dependence (s.d./mean over 8 states) | 0.013 | 0.062 |

Finding: inside the near-field cut-off the learned single-particle response is the Biot-Savart kernel
(ratio 0.96-1.01 for ρ ≤ 1, nearly state independent). Beyond it the response of the model to *one* particle is only
0.2-0.3 of exact for ρ = 3-9 and falls off further out (sign flips for ρ > 13), with a large symmetric part. The
learned far field is not a per-particle superposition; it reacts to the collective structure.

## 5. Item 5: defects

`defects.py` -> `analysis/defects.json`; tab:defects. 18 states (V1-V4, S1, S2 × frames 20, 90, 160), 32^3 nodes.
Uses the new optional `encode(..., center=...)` (default None = unchanged). Harness checked with the exact operator
(rotation 1e-7, superposition 1e-16).

| Defect (median / max) | u | ∇u |
|---|---|---|
| teacher-forced accuracy on the same nodes (scale) | 0.048 / 0.165 | 0.55 / 0.91 |
| superposition, own frames | 0.131 / 0.178 | 0.35 / 0.83 |
| superposition, common frame | 0.154 / 0.250 | 0.34 / 0.84 |
| homogeneity α = −1 | **0.85** / 0.94 | 0.71 / 1.67 |
| homogeneity α = 1/2 | 0.128 / 0.234 | 0.35 / 0.85 |
| homogeneity α = 2 | 0.117 / 0.137 | 0.22 / 0.47 |
| rotation 17° / 45° / 90° about the ring axis | 0.033 / 0.043 / 0.039 (max 0.12) | 0.22 / 0.42 / 0.53 |
| rotation 90° about x | **0.90** / 0.98 | 0.74 / 1.47 |

Notes for the text: (i) ∇u on the 32^3 nodes is dominated by nodes > 10 σ from every particle, where the model's own
gradient error is already 0.55 (median); the ∇u defects should be read against that. (ii) The operator is not odd in
Γ (α = −1): the training data only contain one orientation. (iii) Rotations about the ring axis are well respected for
u (3-4 %); turning the axis across the anisotropic box (90° about x) is outside the training distribution.

## 6. Item 6: near-field profile

`nearfield_profile.py` -> `analysis/nearfield_profile.json`, `figures/fig_profile.pdf`.
- Σ_c m_c a_c(ρ) vs a*(ρ) = −(ρ² + 5/2)/(4π(ρ² + 1)^{5/2}): relative L2 on [0, 4] 0.23 (0.27 with the cosine
  cut-off envelope); at ρ = 0 −0.138 vs −0.199, at ρ = 1 −0.039 vs −0.049.
- Unit check with one isolated particle: model code path vs hand formula 7e-8; explicit near term / exact velocity
  = 0.59 at ρ = 1, 0.17 at ρ = 2. The explicit kernel carries ~70 % of the core velocity; the decoder MLP (which
  also receives V and T) supplies the rest — the full single-particle response is exact to 4 % for ρ < 3 (item 4).
- fig_profile also shows the profile times the cut-off envelope (dashed), not in the brief; drop it if unwanted.

## 7. Item 7: latent probes and spectral response

**7a** `latent_probes.py` -> `analysis/latent_probes.json`, `figures/fig_probes.pdf`. Hidden fields read by running the
FNO modules in neuralop's order (asserted equal to `model.fno`); ridge fitted from normal equations (T1-T8, every 10th
frame), λ on V1-V4, error on S1, S2. curl ψ = u verified to 8e-8 (ψ = Σ (r² + 3/2σ²)/(4π(r²+σ²)^{3/2}) Γ_p).

| stage | ω | u | u_far | ψ |
|---|---|---|---|---|
| h_0 (lifting) | 0.54 | 0.70 | 0.88 | 0.64 |
| h_1 | 0.60 | 0.46 | 0.53 | 0.54 |
| h_2 | 0.63 | 0.41 | 0.45 | 0.62 |
| h_3 | 0.64 | 0.35 | 0.38 | 0.65 |
| h_4 | 0.66 | 0.29 | 0.22 | 0.57 |
| latent (projected) | 0.63 | 0.28 | 0.21 | 0.62 |

The processor builds the (far) velocity layer by layer; vorticity is best read before the processor; ψ is never
linearly available. ("t = 0..4" was read as the lifting output and the four Fourier layers.)

**7b** `spectral_response.py` -> `analysis/spectral_response.json`; tab:defects.
- As in the paper's Sec. 11.3 (main result): S2 frame 60, the encoded grid perturbed by single Fourier modes along y,
  m = 1..12, response at the same mode after each stage. The gain is **flat in k** (log-log slope −0.03 at h_4,
  −0.01 for the latent, against −1 for the Biot-Savart multiplier); 70-75 % of the response stays at the forced mode;
  linear to 1e-3 (ε vs ε/2). For m ≥ 5 the gain is identical for every m (those modes are outside the FNO's kept
  modes on the padded grid; only the pointwise path responds). The processor does not implement a 1/|k| solve.
- Supplementary, end to end (what the brief literally describes): Γ_p(1 + ε cos k y_p), k ∈ [0.5, 40], velocity
  response at particles / grid nodes vs exact: transfer ratio 0.89 / 0.83 (k ≤ 10), slopes −0.28 / −0.45 vs exact
  −0.25 / −0.38, linearity defect ≤ 5e-3. The end-to-end decay therefore comes from encoder + decoder + near field.

## 8. Item 8: small checks

- **8a** `fixed_box_memory.py` (chain stage MEM) -> `analysis/fixed_box_memory.json`. One training step (4 operator
  losses + a dynamics loss over H = 6 and 10 on the largest training case) for the co-moving 24×24×28 box, a fixed
  24×24×70 box with the same modes, and with modes scaled to 12×12×35. Measured on the **navier RTX 2000 Ada
  (16 GB, 15.6 GiB usable)**. **Everything fits.** Peak allocated: co-moving 9.41 GiB; fixed 24×24×70 with the same
  modes 12.75 GiB; fixed with modes 12×12×35 13.63 GiB. Identical for H = 6 and 10 because training checkpoints each
  rollout step (`torch.utils.checkpoint` in `dynamics_loss`), so the peak is the backward pass of one step, not the
  horizon. Split (scratch check, H = 10): field losses 2.5 / 3.6 GiB, dynamics 9.45 / 13.68 GiB (co-moving / fixed
  12×12×35); 1.46 GiB of that is the training data held on the GPU.
  **Paper:** do not say a fixed box would not fit in memory. It costs +45 % peak memory and 2.5× the latent nodes
  (and step time), with 2 GiB to spare on a 16 GB card; the argument for the co-moving frame has to be accuracy /
  cost (the absolute-frame ablation row), not feasibility.
- **8b** "worst" rows (max over S1, S2 and over O1-O4; smallest VPT; "div." if any case diverged) added to tab:tf_all
  and tab:rollout_all (`tables.py`, `WORST_GROUPS`).
- **8c** `core_rotation.json` copied to `.experiments/paper_ft/measurements/` and committed (58e5194, force-added
  because `.experiments/` is gitignored; that commit contains only this file). Percentiles are in numbers.md
  ("Core rotation per saved interval").
- **8d** Hardware above. Wall times: every run of the chain is in `wall_times.log` with its GPU. Stage 1-2 of the
  paper model: 1.56 h / 80 epochs; stage 3 (FT): 2.62 h / 14 epochs (from history.json; the GPU was not recorded
  for these two runs; per-epoch times match the 5070 Ti). Stage-3 retrains on the 5070 Ti: 1527-2261 s each.
  Single-task trainings on navier: see item 3. Evaluations: 7-1736 s each, GPU in `wall_times.log`.

---------------------------------------------------------------------------------------------------------

## 9. Done differently from the brief

1. Item 1 hit the STOP; targets fixed and everything re-evaluated (your decision), models not retrained.
2. Item 4: finite differences in float64 instead of jvp (not supported by PyTorch for this model).
3. Item 7b: the main result follows the paper's Sec. 11.3 definition (encoded-grid Fourier modes, per layer); the
   Γ-perturbation version is reported as supplementary.
4. Item 3: grid-only uses `operator_epochs = 80` so that all its epochs are operator epochs; both single-task runs use
   `score_exclude` for checkpoint selection. Run on navier (your choice), so its times are not comparable with the
   5070 Ti times.
5. Item 8a: measured on the RTX 2000 Ada.
6. fig_profile has one extra dashed line (profile × envelope).
8. fig_latent: printed at 0.6 FULL × 0.55 FULL instead of FULL × 0.55 FULL. The panels have a fixed aspect, so at the
   brief's height they only fill 0.6 of the width; at full width the PDF had blank side margins.
9. tab:ablation: the particle-only row shows "--" in the grid columns (its grid head is untrained; the raw values,
   1.49 and 18.9, are meaningless), and neither single-task row is bold-eligible in the columns it does not train.
10. The work after the single-task trainings was split over two GPUs (`run_euler_split.sh` on euler: grid-only
   evaluation, R2, the five R3 inference-time rows, figures; navier: particle-only stage 3 and evaluation, MEM, tables).
7. figS1 and figS2 are named in the paper's appendix TODOs but specified nowhere (not in the brief, not in any
   script); not made.

## 10. Sentences in the paper to change

- Particle gradient targets "within 0.03 %" -> median 0.11 %, max 0.41 %.
- FLOWVPM grid velocity "1.4-5 %" -> 0.29-5.4 % (G1 23 % is right).
- Grid vorticity targets: state that they are the exact vorticity of the particle field, and that training used
  FLOWVPM's probe-particle vorticity (error up to 19 %, median 1.6 %).
- κ "about 33" -> median 27.7 (p10-p90 13-101).
- "stretching error larger than the stretching itself" -> 24 % relative error of the rate computed from ∇u_θ.
- Abstract ("Four numbers"), from the regenerated numbers.md:
  - in-regime field error "0.047 (u) / 0.044 (omega)" -> **0.048 / 0.042** (test in regime, S1 and S2);
  - particle velocity 0.023 -> **0.023** (unchanged);
  - "19 of 20 pass-throughs, first within 2 %" -> 19 of 20, but the first-event timing error is **mean 2.3 %, max
    6.5 %**: "within 2 %" is wrong, say "within 7 % (mean 2.3 %)";
  - "field reconstruction 10-14× faster than direct summation at 64³-128³" -> field reconstruction alone at N = 5760:
    **9.7× (64³), 12.3× (96³), 13.5× (128³)**, i.e. "10-14×" holds if rounded. You asked earlier that the comparison be
    evolution + reconstruction together; per saved frame that is 2.4× (64³) to 8.0× (128³) against GPU direct
    summation and 42-281× against FLOWVPM's FMM on the CPU. Quote the combined figure, or say explicitly that 10-14×
    is reconstruction alone.
- Sec. 1, "We do not test whether joint training improves either task over a single-task model." -> we now test it;
  replace with the item-3 result (single-task models match or beat MT-GINO on their own task; the gain of the shared
  latent is one network/one pass for both outputs). The motivation paragraph citing Caruana (1997) ("can improve
  generalization over separate single-task models") should not suggest that this happens here.
- Sec. 5.2 says a fixed box "at a given number of nodes" would be too coarse. That is right; if a reviewer asks why
  not keep the spacing: a fixed box at the co-moving spacing needs 24×24×70 nodes (2.5×) and +45 % peak training memory
  (13.6 of 15.6 GiB), so it is affordable here; do not argue from memory, argue from cost and the absolute-frame
  ablation row (E(u) 0.097 vs 0.055).
- Sec. 11.2 and 11.3 are [TODO] placeholders; fill them from items 4 and 7b: the learned G is the Biot-Savart kernel
  inside the near-field cut-off (profile ratio 0.96, skew defect 0.20) and only 0.2-0.3 of it beyond (far field is a
  collective, not a per-particle, response); the processor's gain is flat in k (slope −0.03 vs −1), it does not
  implement the |k|^-1 multiplier of Sec. 5.4 — the |k| decay end to end comes from encoder, decoder and near field.

## 11. All code changes

Model / training code (default behaviour unchanged):
- `gino/model/vortex_operator.py`: `encode(..., center=None)` optional centre override.
- `gino/training/vortex_trainer.py`: `score()` honours an optional `score_exclude` list (default empty; same score).
- `scripts/train_vortex.py` (earlier session): `--init` refuses a model-config mismatch (except `conservation`).
- `scripts/paper/timing.py` and `scripts/paper_ft/timing.py`: grid decode in `model_frame` uses the query chunk
  (bug: the grid was split into N-sized chunks); timing re-measured on euler.

New scripts in `scripts/paper_ft/` this round: `check_targets.py`, `vorticity_target_effect.py`,
`fix_grid_vorticity.py`, `stretching_conditioning.py`, `greens_function.py`, `defects.py`, `nearfield_profile.py`,
`latent_probes.py`, `spectral_response.py`, `fixed_box_memory.py`, `analysis_numbers.py`, `run_euler_split.sh`.
Changed: `tables.py` (worst rows, grid-only `^` and particle-only `*` row kinds, tab:defects, analysis section with an
item-3 block, `--analysis`, `--history-s12`), `figures.py` (fig_latent, `--latents`; earlier: fig_parity frame-0
fix, label fixes),
`run_paper_ft.sh` (R9, MEM, new rows, core_rotation path, `--analysis`, `--latents`).
Data: `grid_vorticity` in the 19 archives of `processed_data/vortex_rings_v2` replaced by the exact vorticity
(original kept in the same archive).

## 12. Final list for the paper

All with the paper model FT unless stated. Figures: `.experiments/paper_ft/figures/<name>.pdf` (+ .png);
tables: `.experiments/paper_ft/tables/`. Regenerate everything with
`STAGES="figures tables" bash scripts/paper_ft/run_paper_ft.sh` (inputs below already exist).

### Figures

| Paper | File | Shows | Made by (data) |
|---|---|---|---|
| Fig. 1-3 | (in the manuscript already) | schematics | -- |
| Fig. 4 | `fig_fields` | S2 at its first pass-through, y = 0: \|u\|, ω_y — reference, model, error | `figures.py` (R1 `eval/all`, checkpoint) |
| Fig. 5 | `fig_tf_accuracy` | teacher-forced errors, all 19 cases: grid (u, ω) and particles (u, ∇u, s) | `figures.py` (R1) |
| Fig. 6 | `fig_parity` | parity of u, ∇u, s at the particles, S1 and S2 | `figures.py` (R1) |
| Fig. 7 | `fig_rings` | S1, S2, V4: ring axial position and radius vs t*, pass-through ticks | `figures.py` (R1, R2) |
| Fig. 8 | `fig_snapshots` | S2 rollout at steps 0/60/120/180, side and top views | `figures.py` (R1) |
| Fig. 9 | `fig_error_growth` | six in-regime cases: D, e_ring, core ratio vs t*; model, exact operator, persistence | `figures.py` (R1, R2) |
| Fig. 10 | `fig_transfer` | transfer: N (V3 vs V4), grid (T6 32³ vs G1 64³), time step (O4 at Δt/4) | `figures.py` (R1) |
| Fig. 11 | `fig_out_of_regime` | O1-O4: field error, fraction outside the box, D vs t* | `figures.py` (R1) |
| Fig. 12 | `fig_windows` | 132 windows: e_ring vs intervals, model vs exact, exponential fit | `windowed_rollouts.py` (R5) |
| Fig. 13 | `fig_cost` | cost vs N and grid size: MT-GINO, GPU direct, FLOWVPM FMM | `timing.py`, `timing_fmm.jl` (R6, R6fmm) |
| Fig. 14 | `fig_stage3` | what stage 3 adds: D, core ratio, ring asymmetry for S2CK, S2CK + projection, FT | `figures.py` (R1, R3, S3) |
| Fig. 15 | `fig_probes` | linear probes of ω, u, u_far, ψ per layer | `latent_probes.py` (item 7a) |
| Fig. 16 | `fig_greens` | learned vs exact single-particle kernel | `greens_function.py` (item 4) |
| Fig. 17 | `fig_profile` | near-field profile vs a*(ρ) | `nearfield_profile.py` (item 6) |
| Fig. 18 | `fig_latent` | PC1-3 of the latent field, S2 | `export_latents.py` (R7) + `figures.py` |
| App. C | `figA_training` | training histories, stages 1-2 and 3 | `figures.py` (history.json) |
| App. D | `figA_all_cases_rings`, `figA_all_cases_errors` | per-case rollouts | `figures.py` (R1) |
| App. C/D | figS1, figS2 | named in the TODOs, specified nowhere | **not made**: define or drop |

### Tables

| Label | File | Content |
|---|---|---|
| tab:tf_all | `tab_tf_all.tex` | teacher-forced errors per case, group means, worst rows (8b) |
| tab:rollout_all | `tab_rollout_all.tex` | rollout metrics per case, worst rows (8b) |
| tab:ablation | `tab_ablation.tex` | seeds, persistence, exact operator, inference-time variants, stage rows, retrained ablations, single-task rows (item 3) |
| tab:defects | `tab_defects.tex` | defects, Green's function, spectral response (items 4, 5, 7b) |
| Tables 1-3 | (in the manuscript) | operator sizes, training settings, cases |
| App. B | -- | "Table from edit E44e": not part of this pipeline |
| numbers | `numbers.md` | every quoted number with its script and file |

### Experiments (stage of `run_paper_ft.sh` -> output)

| Stage | Experiment | Output |
|---|---|---|
| M0 | model choice S2CK vs FT (+ seeds) | `model_choice/`, `model_choice.md` |
| R1 | FT on all 19 cases, teacher-forced + rollouts | `eval/all` |
| R2 | exact operator in the same integrator, 2/4/8 substeps | `eval/exact_sub{2,4,8}` |
| R3, S3 | inference-time ablations; stage-1 and stage-1-2 rows; S2CK + projection | `eval/{no_residual,...,stages12_proj}` |
| R4ft | retrained ablations (no near field, mean encoder, absolute frame, stretching) + 2 seeds, stage 3 | `eval/retrain_*_ft` |
| R9 | single-task ablations (item 3) | `eval/retrain_grid_only`, `eval/retrain_particle_only_ft` |
| R5 | windowed rollouts | `measurements/windows.json` |
| R6, R6fmm | timing, MT-GINO / direct / FMM | `measurements/timing.json`, `timing_fmm.json` |
| R7 | latents, super-resolution | `measurements/latents/` |
| R8 | core rotation per interval | `measurements/core_rotation.json` (committed) |
| MEM | fixed-box memory (8a) | `analysis/fixed_box_memory.json` |
| items 1, 2, 4-7 | targets, stretching conditioning, Green's function, defects, near-field profile, probes, spectral response | `analysis/*.json` |

### Code

- Model and training: `gino/` (two optional additions, default off), `scripts/train_vortex.py`,
  `scripts/evaluate_vortex.py`, configs `configs/vortex_gino_full.yaml` (stages 1-2), `configs/vortex_gino_finetune.yaml`
  (stage 3).
- Paper pipeline: `scripts/paper_ft/` (driver `run_paper_ft.sh`, two-GPU helper `run_euler_split.sh`, `figures.py`,
  `tables.py`, `analysis_numbers.py`, `common.py`, and one script per measurement/analysis listed above).
- Data fix: `scripts/paper_ft/fix_grid_vorticity.py` (already applied to `processed_data/vortex_rings_v2`).
