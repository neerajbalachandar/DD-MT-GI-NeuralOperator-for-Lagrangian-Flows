#!/usr/bin/env bash
# Second-GPU share of the work left after the single-task trainings (2026-12-17).
# navier (GPU 1) keeps: particle-only stage 3, the particle-only evaluation, MEM, then the tables.
# This script (GPU 2, euler) takes everything that does not need the particle-only model:
#   1. evaluation of the grid-only model (R9 row of tab:ablation)
#   2. R2: exact operator, 2 / 4 / 8 substeps, against the exact grid vorticity
#   3. R3: the five inference-time rows (no residual, no relaxation, 1 / 4 substeps, impulse)
#   4. figures (they need R2, not R9)
# Run from anywhere on euler with neuralop-env active:   bash scripts/paper_ft/run_euler_split.sh
# Markers in .experiments/paper_ft/analysis/: split_gpu2.started, split_gpu2.done ("exit <status>").
# navier waits for split_gpu2.done before the tables; if navier finished first and took over
# (split_gpu1.took_over exists), this script does nothing.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHON="${PYTHON:-python}"
PAPER=.experiments/paper_ft; A=$PAPER/analysis; EV=$PAPER/eval
DATA_ROOT=processed_data/vortex_rings_v2
G12=.experiments/checkpoints/ablation_grid_only
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [[ -f $A/split_gpu1.took_over ]]; then echo "navier already ran this part ($A/split_gpu1.took_over); nothing to do"; exit 0; fi
if [[ -f $A/split_gpu2.done ]]; then echo "already done: $(cat $A/split_gpu2.done)"; exit 0; fi
echo "$(date '+%F %T') $(hostname)" > $A/split_gpu2.started
gpu() { "$PYTHON" -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')" 2>/dev/null; }
echo "python: $(command -v "$PYTHON")   GPU: $(gpu)"

status=0
out=$EV/retrain_grid_only     # same command as the R9 stage of run_paper_ft.sh
if [[ -f $out/metrics.json ]]; then echo "   [skip] $out exists"
else
    echo "== R9 (grid-only evaluation)"
    t0=$SECONDS
    "$PYTHON" -W ignore scripts/evaluate_vortex.py --data-root "$DATA_ROOT" --out "$out" \
        --checkpoint "$G12/best_model.pt" --splits train val test --no-plots --no-figure-data --rollout-steps 1 \
        2>&1 | tee "$out.log" | grep -E "^\[case\]|^\[model\]|^\[done\]|Error" | cut -c1-160
    [[ -f $out/metrics.json ]] || status=1
    echo "evaluation $out: $((SECONDS - t0)) s on $(gpu)" | tee -a "$PAPER/wall_times.log"
fi
STAGES="R2 R3 figures" bash scripts/paper_ft/run_paper_ft.sh 2>&1 | tee $A/chain_euler_split.log
st=${PIPESTATUS[0]}; [[ $st -ne 0 ]] && status=$st
echo "exit $status $(date '+%F %T')" > $A/split_gpu2.done
echo "finished with status $status"
