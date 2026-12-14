# Repository guide (branch `v2`)

`v2` contains only the VortexGINO pipeline used for the paper. The legacy shared-latent GINO
(dual decoder, leapfrogging pretrain/rollout configs, notebooks, old tests) lives on the older
branches (`modules`, `final`, `main`).

## Layout

| Path | Purpose |
|---|---|
| `datagen_code/` | FLOWVPM data generation (Julia). `run.sh vortexrings` runs `training_sweep.jl` over the case plan; raw output goes to `datagen_code/training_data/` (not tracked). |
| `scripts/build_vortex_dataset.py`, `gino/data/vortex_raw.py` | Lossless per-case export of the raw FLOWVPM output to `processed_data/vortex_rings_v2/<case>.npz` + `manifest.json`: all particles, exact particle velocity / gradient (self term completed), exact Winckelmans Biot–Savart grid velocity, FLOWVPM vorticity. Also the analytic evaluator `winckelmans_velocity_jacobian`. |
| `gino/data/vortex_frames.py` | GPU-resident case store, ring membership and ring diagnostics. |
| `gino/model/vortex_operator.py` | `VortexGINO`: co-moving latent box, Γ-linear summed encoder, FNO, decoder with equivariant near-field kernel (analytic gradient), learned circulation-rate head, coupled RK4 substeps with FLOWVPM relaxation and learned residual; optional net-circulation / impulse projections; cell-list neighbour search. |
| `gino/model/exact_operator.py` | `ExactVortexOperator`: exact Winckelmans u, ∇u inside the same stepper (dΓ/dt = JᵀΓ, no residual). Baseline for the error decomposition. |
| `gino/training/vortex_trainer.py`, `scripts/train_vortex.py` | Operator phase (grid u/ω, particle u/∇u, circulation rate), then joint phase with multi-step rollout losses; EMA weights; per-phase best checkpoints; resume. |
| `configs/vortex_gino_full.yaml` | Configuration of the paper model. `configs/vortex_gino_finetune.yaml`: long-horizon fine-tune (ablation row). |
| `scripts/evaluate_vortex.py`, `visualization/vortex_plots.py` | Teacher-forced reconstruction + 180-step rollouts on all cases, conservation diagnostics, `summary.md`, per-case plots; switches for every ablation (`--operator exact`, `--no-residual`, `--no-relaxation`, `--substeps`, `--impulse-projection`, ...). |
| `scripts/paper/` | Everything for the paper: runs, tables, figures (see below). |
| `tests/` | Physics, invariance and data-consistency tests (`pytest tests`). |

## Local-only outputs (gitignored)

```
.experiments/
  checkpoints/
    vortex_gino_full/          paper model: best_model.pt, best_operator.pt, history.json, config.json, train.log
    vortex_gino_finetune/      long-horizon fine-tune
    ablation_<name>/           retrained ablations (no_near_field, mean_encoder, absolute_frame_eq,
                               stretching) and extra seeds (seed1, seed2)
  paper/
    eval/<name>/               evaluate_vortex.py outputs (metrics.json, summary.md, plots, trajectories)
    measurements/              windows.json, timing.json, timing_fmm.json, latents/
    tables/                    tab_tf_all.tex, tab_rollout_all.tex, tab_ablation.tex, numbers.md
    figures/                   all paper figures (PDF + PNG)
    logs/                      driver logs
processed_data/vortex_rings_v2/   training / evaluation archives
datagen_code/training_data/       raw FLOWVPM output
```

## Reproducing the paper

```bash
python scripts/build_vortex_dataset.py                       # raw FLOWVPM -> processed_data/vortex_rings_v2
python scripts/train_vortex.py --config configs/vortex_gino_full.yaml
bash scripts/paper/run_revision.sh                           # R1-R3, R5-R8, tables, figures
STAGES="R4" bash scripts/paper/run_revision.sh               # retrained ablations + seeds (long)
```

`run_revision.sh` stages:

| Stage | What it does | Script |
|---|---|---|
| R1 | all 19 cases, teacher-forced + rollouts, trajectories | `evaluate_vortex.py` |
| R2 | exact operator in the same stepper, 2 / 4 / 8 RK4 substeps | `evaluate_vortex.py --operator exact` |
| R3 | evaluation-time ablations, operator-phase checkpoint, fine-tune | `evaluate_vortex.py` |
| R4 | retrained ablations and extra seeds | `train_vortex.py` + `evaluate_vortex.py` |
| R5 | 60-interval windowed rollouts, model and exact operator | `paper/windowed_rollouts.py` |
| R6 | GPU cost per saved frame (evolve dt + field on a grid) and per evaluation, model vs direct summation | `paper/timing.py` |
| R6fmm | FLOWVPM fast multipole method (CPU): same frames (4 `nextstep` + probe field) and evaluations | `paper/timing_fmm.jl` |
| R7 | FNO latents and V3-vs-V4 resolution differences | `paper/export_latents.py` |
| R8 | core rotation per saved interval from stored particle velocities (data only; substep choice) | `paper/core_rotation.py` |
| tables | LaTeX tables + `numbers.md` (every quoted value) | `paper/tables.py` |
| figures | all figures | `paper/figures.py` |

Environment variables: `PYTHON`, `CKPT`, `PAPER` (default `.experiments/paper`), `STAGES`, `SEEDS`,
`FT_CKPT`, `JULIA`, `JULIA_PROJECT`, `JULIA_NUM_THREADS`. An evaluation whose `metrics.json` exists is skipped.
Case IDs (T1–T8, V1–V4, S1–S2, O1–O4, G1) and all metric definitions are in `scripts/paper/common.py`.

## Data corrections relative to the legacy pipeline

These matter for the paper's data section:

- All particles are kept (the legacy pipeline truncated N320/N640 cases to 2048 particles).
- Frame 0 has zero FLOWVPM particle velocity / gradient (written before the first evaluation) and is masked.
- FLOWVPM's particle ∇u omits the self-induced term; it is completed with `2.5/(4π σ³)[Γ]×`.
- FLOWVPM grid velocity includes the effect of the injected grid probe particles (1.4–5 %, 23 % on 64³);
  it is replaced by the exact Biot–Savart field of the particles.
- Vorticity targets are analytic (finite differences on the coarse grid alias the σ = 0.1 cores).
- The 64³-grid test case (G1) shares its initial condition with a training case and is used only as a
  field super-resolution check.
