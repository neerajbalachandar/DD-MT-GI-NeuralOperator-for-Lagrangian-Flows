#!/usr/bin/env bash
# All runs, tables and figures required by the paper revision (runs R1-R8, plots P01-P19).
#
#   bash scripts/paper/run_revision.sh                         # everything except the retraining (R4)
#   STAGES="R4" bash scripts/paper/run_revision.sh             # only the retrained ablations (long)
#   STAGES="tables figures" bash scripts/paper/run_revision.sh # regenerate tables + figures only
#
# Environment variables (all optional):
#   PYTHON     python interpreter                                   (default: python)
#   CKPT       checkpoint used for the paper                        (default: .experiments/checkpoints/vortex_gino_full/best_model.pt)
#   RUN_DIR    its run directory (history.json, best_operator.pt)   (default: dirname of CKPT)
#   CONFIG     training config of CKPT (for R4 retraining)          (default: configs/vortex_gino_full.yaml)
#   DATA_ROOT  processed archives                                   (default: processed_data/vortex_rings_v2)
#   PAPER      output root                                          (default: .experiments/paper)
#   STAGES     subset of: R1 R2 R3 R4 R5 R6 R6fmm R7 R8 tables figures (default: all but R4)
#   JULIA      julia binary for R6fmm                               (default: julia)
#   JULIA_PROJECT  Julia project with FLOWVPM                       (default: ../ i.e. ~/FLOWUnsteady)
#   JULIA_NUM_THREADS  CPU threads for the FMM                      (default: all cores)
#   SEEDS      extra seeds of the full model for R4                 (default: "1 2")
#   FT_CKPT    long-horizon fine-tuned checkpoint, evaluated in R3 as an extra ablation row if it exists
#              (default: .experiments/checkpoints/vortex_gino_finetune/best_model.pt)
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON="${PYTHON:-python}"
CKPT="${CKPT:-.experiments/checkpoints/vortex_gino_full/best_model.pt}"
RUN_DIR="${RUN_DIR:-$(dirname "$CKPT")}"
CONFIG="${CONFIG:-configs/vortex_gino_full.yaml}"
DATA_ROOT="${DATA_ROOT:-processed_data/vortex_rings_v2}"
PAPER="${PAPER:-.experiments/paper}"
STAGES="${STAGES:-R1 R2 R3 R5 R6 R6fmm R7 R8 tables figures}"
JULIA="${JULIA:-julia}"
JULIA_PROJECT="${JULIA_PROJECT:-$(cd .. && pwd)}"
SEEDS="${SEEDS:-1 2}"
FT_CKPT="${FT_CKPT:-.experiments/checkpoints/vortex_gino_finetune/best_model.pt}"
EV="$PAPER/eval"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$EV" "$PAPER/measurements"
has() { [[ " $STAGES " == *" $1 "* ]]; }
evaluate() {   # evaluate <out-name> <extra args...>
    local name=$1; shift
    if [[ -f "$EV/$name/metrics.json" ]]; then echo "   [skip] $EV/$name exists"; return; fi
    "$PYTHON" -W ignore scripts/evaluate_vortex.py --data-root "$DATA_ROOT" --out "$EV/$name" "$@" \
        2>&1 | tee "$EV/$name.log" | grep -E "^\[case\]|^\[model\]|^\[done\]|Error" | cut -c1-200
}
echo "checkpoint: $CKPT   output: $PAPER   stages: $STAGES"

if has R1; then
    echo "== R1: all 19 cases (teacher-forced + 180-step rollouts, trajectories for P08)"
    evaluate all --checkpoint "$CKPT" --splits train val test --save-trajectories
fi
if has R2; then
    echo "== R2: exact operator inside the same stepper, 2 / 4 / 8 RK4 substeps, all cases"
    for n in 2 4 8; do
        evaluate "exact_sub$n" --checkpoint "$CKPT" --splits train val test --operator exact --substeps "$n" \
            --no-plots --no-figure-data
    done
fi
if has R3; then
    echo "== R3: evaluation-time ablations (validation + test cases)"
    common=(--checkpoint "$CKPT" --splits val test --no-plots --no-figure-data)
    evaluate no_residual   "${common[@]}" --no-residual
    evaluate no_relaxation "${common[@]}" --no-relaxation
    evaluate substeps1     "${common[@]}" --substeps 1
    evaluate substeps4     "${common[@]}" --substeps 4
    evaluate impulse       "${common[@]}" --impulse-projection
    evaluate impulse_netcirc "${common[@]}" --impulse-projection --net-circulation-projection
    evaluate operator_phase --checkpoint "$RUN_DIR/best_operator.pt" --splits val test --no-plots --no-figure-data
    if [[ -f "$FT_CKPT" && "$FT_CKPT" != "$CKPT" ]]; then
        evaluate finetuned --checkpoint "$FT_CKPT" --splits val test --no-plots --no-figure-data
    fi
fi
if has R4; then
    echo "== R4: retrained ablations (same seed) + extra seeds of the full model ($CONFIG)"
    declare -A ABL=(
        [no_near_field]="--set model.near_field.enabled=false"
        [stretching]="--set model.gamma_dynamics=stretching"
        [mean_encoder]="--set model.encoder_reduction=mean"
        # fixed box covering the whole trajectory, same latent grid and parameter count as the full model
        # (a 24x24x70 grid at the co-moving spacing has 48M parameters and does not fit 16 GB in rollout training)
        [absolute_frame_eq]="--set model.frame=absolute --set model.absolute_center=[0.0,0.0,5.5] --set model.box_half_extent=[2.8,2.8,8.3]"
    )
    for s in $SEEDS; do ABL[seed$s]="--set seed=$s"; done
    for name in "${!ABL[@]}"; do
        rd=".experiments/checkpoints/ablation_$name"
        if [[ ! -f "$rd/best_model.pt" ]]; then
            mkdir -p "$rd"
            # shellcheck disable=SC2086
            "$PYTHON" -W ignore scripts/train_vortex.py --config "$CONFIG" --set "data.root=$DATA_ROOT" \
                --set "training.run_dir=$rd" ${ABL[$name]} 2>&1 | tee -a "$rd/train.log" | grep -E "^\[epoch|Error" || true
        fi
        evaluate "retrain_$name" --checkpoint "$rd/best_model.pt" --splits val test --no-plots --no-figure-data
    done
fi
if has R5; then
    echo "== R5: windowed rollouts (horizon 60, starts 1, 11, 21, ...), model + exact operator"
    "$PYTHON" -W ignore scripts/paper/windowed_rollouts.py --checkpoint "$CKPT" --data-root "$DATA_ROOT" \
        --out "$PAPER/measurements/windows.json"
fi
if has R6; then
    echo "== R6: timing per saved frame (evolve dt + field) and per evaluation (cell-list search; median of 5 after 2 warm-ups)"
    "$PYTHON" -W ignore scripts/paper/timing.py --checkpoint "$CKPT" --out "$PAPER/measurements/timing.json"
fi
if has R6fmm; then
    echo "== R6fmm: FLOWVPM FMM (CPU, data-generation settings): per saved frame (4 nextstep + probe field) and per evaluation"
    # glibc >= 2.41 refuses libraries flagged with an executable stack (Julia 1.10.2's libopenlibm);
    # this tunable restores the old behaviour and is ignored by older glibc versions.
    GLIBC_TUNABLES="${GLIBC_TUNABLES:-glibc.rtld.execstack=2}" \
    JULIA_NUM_THREADS="${JULIA_NUM_THREADS:-$(nproc)}" "$JULIA" --project="$JULIA_PROJECT" \
        scripts/paper/timing_fmm.jl "$PAPER/measurements/timing_fmm.json"
fi
if has R7; then
    echo "== R7: latent export (S2 frames 20/40/70, V3/V4 frame 40) + V3-vs-V4 differences"
    "$PYTHON" -W ignore scripts/paper/export_latents.py --checkpoint "$CKPT" --data-root "$DATA_ROOT" \
        --out "$PAPER/measurements/latents"
fi
if has R8; then
    echo "== R8: core rotation per saved interval from the stored FLOWVPM particle velocities (data only)"
    "$PYTHON" -W ignore scripts/paper/core_rotation.py --data-root "$DATA_ROOT" --out "$PAPER/measurements/core_rotation.json"
fi
if has tables; then
    echo "== tables (tab:tf_all, tab:rollout_all, tab:ablation) + numbers.md"
    rows=(--row "No learned residual=$EV/no_residual" --row "No relaxation=$EV/no_relaxation"
          --row "1 RK4 substep=$EV/substeps1" --row "4 RK4 substeps=$EV/substeps4"
          --row "Operator phase only (no rollout loss)=$EV/operator_phase"
          --row "+ impulse projection=$EV/impulse" --row "+ impulse and net-circulation projection=$EV/impulse_netcirc")
    [[ -f "$EV/finetuned/metrics.json" ]] && rows+=(--row "+ long-horizon fine-tune=$EV/finetuned")
    rows+=(--row midrule
          --row "Retrained: no near-field kernel=$EV/retrain_no_near_field"
          --row "Retrained: mean-reduction encoder=$EV/retrain_mean_encoder"
          --row "Retrained: absolute frame (same latent grid)=$EV/retrain_absolute_frame_eq"
          --row "Retrained: \$\\widehat{\\nabla\\mathbf{u}}^{\\top}\\boldsymbol{\\Gamma}\$ stretching=$EV/retrain_stretching")
    seeds=(); for s in $SEEDS; do [[ -f "$EV/retrain_seed$s/metrics.json" ]] && seeds+=("$EV/retrain_seed$s"); done
    "$PYTHON" -W ignore scripts/paper/tables.py --eval-all "$EV/all" --exact "$EV/exact_sub2" \
        --exact-substeps "4=$EV/exact_sub4" "8=$EV/exact_sub8" "${rows[@]}" ${seeds[@]+--seeds "${seeds[@]}"} \
        --windows "$PAPER/measurements/windows.json" --timing "$PAPER/measurements/timing.json" --fmm "$PAPER/measurements/timing_fmm.json" \
        --superres "$PAPER/measurements/latents/superres.json" --core-rotation "$PAPER/measurements/core_rotation.json" \
        --history "$RUN_DIR/history.json" --out "$PAPER/tables"
fi
if has figures; then
    echo "== figures P01, P03-P14, P16-P19"
    "$PYTHON" -W ignore scripts/paper/figures.py --eval-all "$EV/all" --exact "$EV/exact_sub2" \
        --windows "$PAPER/measurements/windows.json" --timing "$PAPER/measurements/timing.json" --fmm "$PAPER/measurements/timing_fmm.json" --latents "$PAPER/measurements/latents" \
        --history "$RUN_DIR/history.json" --checkpoint "$CKPT" --data-root "$DATA_ROOT" --out "$PAPER/figures"
fi
echo "done: tables in $PAPER/tables, figures in $PAPER/figures"
