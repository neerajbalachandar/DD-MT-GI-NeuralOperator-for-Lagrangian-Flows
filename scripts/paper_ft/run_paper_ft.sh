#!/usr/bin/env bash
# JCP paper pipeline with ONE model: the fine-tuned checkpoint (FT), PAPER_FIGURES_BRIEF.md.
# Separate from scripts/paper/ (stage-2 model, kept unchanged); outputs go to .experiments/paper_ft and nothing
# under .experiments/paper or .experiments/checkpoints/{vortex_gino_full,vortex_gino_finetune,ablation_*} is
# modified (stage-3 ablations are written to new run directories ablation_<name>_ft).
#
#   STAGES="M0" bash scripts/paper_ft/run_paper_ft.sh            # 0.1: model choice -> $PAPER/model_choice.md
#   bash scripts/paper_ft/run_paper_ft.sh                        # 0.2: everything with FT (after M0 passed)
#   STAGES="R4ft" bash scripts/paper_ft/run_paper_ft.sh          # only the stage-3 retrained ablations (long)
#   STAGES="tables figures" bash scripts/paper_ft/run_paper_ft.sh
#   STAGES="figures_v2 tables" bash scripts/paper_ft/run_paper_ft.sh  # replot round 2 (figures_v2/, O2 excluded)
#
# Stages: M0 R1 R2 R3 S3 R4ft R9 MEM R5 R6 R6fmm R7 tables figures   (R8, core rotation, is data-only: scripts/paper)
#   R9 = single-task ablations (trains 3 models, long), MEM = fixed-box GPU memory test (item 8a)
# Environment variables (all optional):
#   PYTHON     python interpreter                                   (default: python)
#   FT_CKPT    the paper model                                      (default: .experiments/checkpoints/vortex_gino_finetune/best_model.pt)
#   S2_CKPT    stage-2 checkpoint S2CK                              (default: .experiments/checkpoints/vortex_gino_full/best_model.pt)
#   FT_CONFIG  stage-3 config                                       (default: configs/vortex_gino_finetune.yaml)
#   DATA_ROOT  processed archives                                   (default: processed_data/vortex_rings_v2)
#   PAPER      output root                                          (default: .experiments/paper_ft)
#   STAGES     subset of the stages above                           (default: all but M0, R4ft, R6fmm)
#   SEEDS      extra seeds                                          (default: "1 2")
#   R6_PARTS   timing parts to (re)measure: operator field frame (default all; others kept from timing.json)
#   JULIA, JULIA_PROJECT, JULIA_NUM_THREADS   for R6fmm (as in scripts/paper/run_revision.sh)
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON="${PYTHON:-python}"
FT_CKPT="${FT_CKPT:-.experiments/checkpoints/vortex_gino_finetune/best_model.pt}"
S2_CKPT="${S2_CKPT:-.experiments/checkpoints/vortex_gino_full/best_model.pt}"
S2_RUN="$(dirname "$S2_CKPT")"
FT_RUN="$(dirname "$FT_CKPT")"
FT_CONFIG="${FT_CONFIG:-configs/vortex_gino_finetune.yaml}"
DATA_ROOT="${DATA_ROOT:-processed_data/vortex_rings_v2}"
PAPER="${PAPER:-.experiments/paper_ft}"
STAGES="${STAGES:-R1 R2 R3 S3 R5 R6 R7 tables figures}"
SEEDS="${SEEDS:-1 2}"
JULIA="${JULIA:-julia}"
JULIA_PROJECT="${JULIA_PROJECT:-$(cd .. && pwd)}"
EV="$PAPER/eval"
MC="$PAPER/model_choice"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
has() { [[ " $STAGES " == *" $1 "* ]]; }
gpu() { "$PYTHON" -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')" 2>/dev/null; }
evaluate() {   # evaluate <out-dir> <extra args...>
    local out=$1; shift
    if [[ -f "$out/metrics.json" ]]; then echo "   [skip] $out exists"; return; fi
    mkdir -p "$(dirname "$out")"
    local t0=$SECONDS
    "$PYTHON" -W ignore scripts/evaluate_vortex.py --data-root "$DATA_ROOT" --out "$out" "$@" \
        2>&1 | tee "$out.log" | grep -E "^\[case\]|^\[model\]|^\[done\]|Error" | cut -c1-160
    echo "evaluation $out: $((SECONDS - t0)) s on $(gpu)" | tee -a "$PAPER/wall_times.log"
}
mkdir -p "$PAPER" "$EV" "$PAPER/measurements"
echo "FT: $FT_CKPT   S2CK: $S2_CKPT   output: $PAPER   stages: $STAGES"

# ------------------------------------------------------------------------------------------- 0.1
if has M0; then
    echo "== M0: S2CK vs FT on all 19 cases, identical settings (R1 settings); seeds of S2CK for the noise level"
    common=(--splits train val test --no-plots --no-figure-data)
    evaluate "$MC/s2ck"  --checkpoint "$S2_CKPT" "${common[@]}"
    evaluate "$MC/ft"    --checkpoint "$FT_CKPT" "${common[@]}"
    for s in $SEEDS; do
        evaluate "$MC/seed$s" --checkpoint ".experiments/checkpoints/ablation_seed$s/best_model.pt" "${common[@]}"
    done
    "$PYTHON" -W ignore scripts/paper_ft/step_timing.py --checkpoints "s2ck=$S2_CKPT" "ft=$FT_CKPT" \
        --data-root "$DATA_ROOT" --out "$MC/step_timing.json"
    (cd scripts/paper_ft && "$PYTHON" -W ignore model_choice.py --dir "../../$MC" --out "../../$PAPER/model_choice.md")
fi

# ------------------------------------------------------------------------------------------- 0.2 (CKPT = FT)
if has R1; then
    echo "== R1: FT on all 19 cases (teacher-forced + rollouts, trajectories)"
    evaluate "$EV/all" --checkpoint "$FT_CKPT" --splits train val test --save-trajectories
fi
if has R2; then
    echo "== R2: exact operator inside the FT stepper, 2 / 4 / 8 RK4 substeps, all cases"
    for n in 2 4 8; do
        evaluate "$EV/exact_sub$n" --checkpoint "$FT_CKPT" --splits train val test --operator exact --substeps "$n" \
            --no-plots --no-figure-data
    done
fi
if has R3; then
    echo "== R3: inference-time ablations of FT and the stage rows (validation + in-regime test)"
    common=(--checkpoint "$FT_CKPT" --splits val test --no-plots --no-figure-data)
    evaluate "$EV/no_residual"   "${common[@]}" --no-residual
    evaluate "$EV/no_relaxation" "${common[@]}" --no-relaxation
    evaluate "$EV/substeps1"     "${common[@]}" --substeps 1
    evaluate "$EV/substeps4"     "${common[@]}" --substeps 4
    evaluate "$EV/impulse"       "${common[@]}" --impulse-projection
    # "Stage 1 only" = operator-phase checkpoint of the full run; "Stages 1-2 only" = S2CK (projection off)
    evaluate "$EV/stage1"   --checkpoint "$S2_RUN/best_operator.pt" --splits val test --no-plots --no-figure-data
    evaluate "$EV/stages12" --checkpoint "$S2_CKPT" --splits val test --no-plots --no-figure-data
fi
if has S3; then
    echo "== S3: S2CK + net-circulation projection (fig_stage3)"
    evaluate "$EV/stages12_proj" --checkpoint "$S2_CKPT" --splits val test --no-plots --no-figure-data \
        --net-circulation-projection
fi
if has R4ft; then
    echo "== R4ft: stage 3 (long-horizon fine-tune) of every retrained ablation, same --set overrides as R4"
    declare -A ABL=(
        [no_near_field]="--set model.near_field.enabled=false"
        [stretching]="--set model.gamma_dynamics=stretching"
        [mean_encoder]="--set model.encoder_reduction=mean"
        [absolute_frame_eq]="--set model.frame=absolute --set model.absolute_center=[0.0,0.0,5.5] --set model.box_half_extent=[2.8,2.8,8.3]"
    )
    for s in $SEEDS; do ABL[seed$s]="--set seed=$s"; done
    for name in no_near_field mean_encoder absolute_frame_eq stretching $(for s in $SEEDS; do echo seed$s; done); do
        src=".experiments/checkpoints/ablation_$name/best_model.pt"
        rd=".experiments/checkpoints/ablation_${name}_ft"
        if [[ ! -f "$src" ]]; then echo "   [missing] $src"; continue; fi
        if [[ ! -f "$rd/best_model.pt" && ! -f "$rd/FAILED" ]]; then
            mkdir -p "$rd"
            t0=$SECONDS
            # shellcheck disable=SC2086
            if "$PYTHON" -W ignore scripts/train_vortex.py --config "$FT_CONFIG" --init "$src" \
                    --set "data.root=$DATA_ROOT" --set "training.run_dir=$rd" ${ABL[$name]} \
                    2>&1 | tee -a "$rd/train.log" | grep -E "^\[init\]|^\[epoch|Error|nan" ; then :; fi
            status=ok; [[ -f "$rd/best_model.pt" ]] || { status=FAILED; echo "training failed, see $rd/train.log" > "$rd/FAILED"; }
            echo "stage-3 training ablation_${name}_ft: $((SECONDS - t0)) s on $(gpu) ($status)" | tee -a "$PAPER/wall_times.log"
        fi
        if [[ -f "$rd/best_model.pt" ]]; then
            evaluate "$EV/retrain_${name}_ft" --checkpoint "$rd/best_model.pt" --splits val test --no-plots --no-figure-data
        fi
    done
fi
if has R9; then
    echo "== R9: single-task ablations (Sec. 4 / 10.2): particle tasks only (stages 1-3), grid tasks only (stages 1-2)"
    S2_CONFIG="${S2_CONFIG:-configs/vortex_gino_full.yaml}"
    PONLY=(--set training.loss_weights.grid_u=0 --set training.loss_weights.grid_w=0 --set "training.score_exclude=[val_grid_u]")
    GONLY=(--set training.loss_weights.particle_u=0 --set training.loss_weights.particle_J=0
           --set training.loss_weights.gamma_rate=0 --set training.loss_weights.step_x=0
           --set training.loss_weights.step_gamma=0 --set training.dynamics_probability=0
           --set training.operator_epochs=80
           --set "training.score_exclude=[val_particle_u,val_particle_J,val_gamma_rate]")
    train_run() {   # train_run <run-dir> <label> <args...>
        local rd=$1 label=$2; shift 2
        if [[ -f "$rd/best_model.pt" || -f "$rd/FAILED" ]]; then echo "   [skip] $rd"; return; fi
        mkdir -p "$rd"; local t0=$SECONDS
        if "$PYTHON" -W ignore scripts/train_vortex.py --set "data.root=$DATA_ROOT" --set "training.run_dir=$rd" "$@" \
                2>&1 | tee -a "$rd/train.log" | grep -E "^\[init\]|^epoch|Error|nan" | cut -c1-200; then :; fi
        local status=ok; [[ -f "$rd/best_model.pt" ]] || { status=FAILED; echo "training failed, see $rd/train.log" > "$rd/FAILED"; }
        echo "$label $(basename "$rd"): $((SECONDS - t0)) s on $(gpu) ($status)" | tee -a "$PAPER/wall_times.log"
    }
    P12=.experiments/checkpoints/ablation_particle_only; G12=.experiments/checkpoints/ablation_grid_only
    train_run "$G12" "stage-1-2 training" --config "$S2_CONFIG" "${GONLY[@]}"
    train_run "$P12" "stage-1-2 training" --config "$S2_CONFIG" "${PONLY[@]}"
    if [[ -f "$P12/best_model.pt" ]]; then
        train_run "${P12}_ft" "stage-3 training" --config "$FT_CONFIG" --init "$P12/best_model.pt" "${PONLY[@]}"
    fi
    # grid-only: teacher-forced only (its rate head is untrained); 1 rollout step keeps the evaluation short
    [[ -f "$G12/best_model.pt" ]] && evaluate "$EV/retrain_grid_only" --checkpoint "$G12/best_model.pt" \
        --splits train val test --no-plots --no-figure-data --rollout-steps 1
    [[ -f "${P12}_ft/best_model.pt" ]] && evaluate "$EV/retrain_particle_only_ft" --checkpoint "${P12}_ft/best_model.pt" \
        --splits val test --no-plots --no-figure-data
fi
if has MEM; then
    echo "== MEM: one training step of a fixed latent box at the co-moving spacing (24 x 24 x 70)"
    "$PYTHON" -W ignore scripts/paper_ft/fixed_box_memory.py --out "$PAPER/analysis/fixed_box_memory.json"
fi
if has R5; then
    echo "== R5: windowed rollouts (horizon 60), FT + exact operator"
    "$PYTHON" -W ignore scripts/paper_ft/windowed_rollouts.py --checkpoint "$FT_CKPT" --data-root "$DATA_ROOT" \
        --out "$PAPER/measurements/windows.json"
fi
if has R6; then
    echo "== R6: timing per saved interval (evolve dt + field) and per evaluation, FT"
    "$PYTHON" -W ignore scripts/paper_ft/timing.py --checkpoint "$FT_CKPT" --out "$PAPER/measurements/timing.json" \
        --parts ${R6_PARTS:-operator field frame}
fi
if has R6fmm; then
    echo "== R6fmm: FLOWVPM FMM (CPU), per saved interval + per evaluation (model-independent)"
    GLIBC_TUNABLES="${GLIBC_TUNABLES:-glibc.rtld.execstack=2}" \
    JULIA_NUM_THREADS="${JULIA_NUM_THREADS:-$(nproc)}" "$JULIA" --project="$JULIA_PROJECT" \
        scripts/paper_ft/timing_fmm.jl "$PAPER/measurements/timing_fmm.json"
fi
if has R7; then
    echo "== R7: latent export with FT"
    "$PYTHON" -W ignore scripts/paper_ft/export_latents.py --checkpoint "$FT_CKPT" --data-root "$DATA_ROOT" \
        --out "$PAPER/measurements/latents"
fi
if has figures; then      # before tables: figures.py writes figure_numbers.json used by numbers.md
    echo "== figures (brief section 2)"
    "$PYTHON" -W ignore scripts/paper_ft/figures.py --eval "$EV/all" --exact "$EV/exact_sub2" \
        --s2ck "$EV/stages12" --s2ck-proj "$EV/stages12_proj" --windows "$PAPER/measurements/windows.json" \
        --timing "$PAPER/measurements/timing.json" --fmm "$PAPER/measurements/timing_fmm.json" \
        --history-s12 "$S2_RUN/history.json" --history-s3 "$FT_RUN/history.json" \
        --checkpoint "$FT_CKPT" --data-root "$DATA_ROOT" --latents "$PAPER/measurements/latents" --out "$PAPER/figures"
fi
if has figures_v2; then  # replot round 2: one file per panel, legend strips, previews (PYVISTA_PATH for fig_particles)
    echo "== figures_v2 (replot round 2)"
    "$PYTHON" -W ignore scripts/paper_ft/figures_v2.py --eval "$EV/all" --exact "$EV/exact_sub2" \
        --windows "$PAPER/measurements/windows.json" --timing "$PAPER/measurements/timing.json" \
        --fmm "$PAPER/measurements/timing_fmm.json" --history-s12 "$S2_RUN/history.json" \
        --history-s3 "$FT_RUN/history.json" --checkpoint "$FT_CKPT" --data-root "$DATA_ROOT" \
        --analysis "$PAPER/analysis" --out "$PAPER/figures_v2"
fi
if has tables; then
    FIGNUM="$PAPER/figures_v2/figure_numbers.json"; [[ -f "$FIGNUM" ]] || FIGNUM="$PAPER/figures/figure_numbers.json"
    echo "== tables (tab:tf_all, tab:rollout_all, tab:ablation) + numbers.md"
    rows=(--row "~No learned residual=$EV/no_residual" --row "~No relaxation=$EV/no_relaxation"
          --row "~1 RK4 substep=$EV/substeps1" --row "~4 RK4 substeps=$EV/substeps4"
          --row "~+ impulse projection=$EV/impulse" --row midrule
          --row "!Stage 1 only=$EV/stage1" --row "!Stages 1--2 only=$EV/stages12" --row midrule
          --row "Retrained: no near-field kernel=$EV/retrain_no_near_field_ft"
          --row "Retrained: mean-reduction encoder=$EV/retrain_mean_encoder_ft"
          --row "Retrained: absolute frame (same latent grid)=$EV/retrain_absolute_frame_eq_ft"
          --row "Retrained: \$\\widehat{\\nabla\\mathbf{u}}^{\\top}\\boldsymbol{\\Gamma}\$ stretching=$EV/retrain_stretching_ft"
          --row midrule --row "*Retrained: particle-only (no grid losses)=$EV/retrain_particle_only_ft"
          --row "!^Retrained: grid-only (stages 1--2, no particle or dynamics losses)=$EV/retrain_grid_only")
    seeds=(); for s in $SEEDS; do [[ -f "$EV/retrain_seed${s}_ft/metrics.json" ]] && seeds+=("$EV/retrain_seed${s}_ft"); done
    "$PYTHON" -W ignore scripts/paper_ft/tables.py --eval-all "$EV/all" --exact "$EV/exact_sub2" \
        --exact-substeps "4=$EV/exact_sub4" "8=$EV/exact_sub8" "${rows[@]}" ${seeds[@]+--seeds "${seeds[@]}"} \
        --windows "$PAPER/measurements/windows.json" --timing "$PAPER/measurements/timing.json" \
        --fmm "$PAPER/measurements/timing_fmm.json" --superres "$PAPER/measurements/latents/superres.json" \
        --core-rotation "$PAPER/measurements/core_rotation.json" --analysis "$PAPER/analysis" \
        --figure-numbers "$FIGNUM" --wall-times "$PAPER/wall_times.log" \
        --model-choice "$MC" \
        --history "$FT_RUN/history.json" --history-s12 "$S2_RUN/history.json" --out "$PAPER/tables"
fi
echo "done: $PAPER"
