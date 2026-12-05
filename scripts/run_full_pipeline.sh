#!/usr/bin/env bash
# End-to-end VortexGINO pipeline: raw FLOWVPM data -> lossless archives -> tests -> training ->
# evaluation (metrics + plots).
#
#   bash scripts/run_full_pipeline.sh                      # full run (several hours)
#   RESUME=1 bash scripts/run_full_pipeline.sh             # continue an interrupted training run
#
# Environment variables (all optional):
#   PYTHON        python interpreter with the requirements installed      (default: python)
#   RAW_ROOT      raw FLOWVPM output (train/validate/test/vortexrings/...) (default: datagen_code/training_data)
#   DATA_ROOT     processed archives                                       (default: processed_data/vortex_rings_v2)
#   CONFIG        training config                                          (default: configs/vortex_gino_full.yaml)
#   RUN_DIR       output directory for checkpoints/logs/evaluation         (default: runs/vortex_gino_full)
#   RESUME=1      resume from $RUN_DIR/last_model.pt if it exists
#   SKIP_TESTS=1  skip the unit tests
#   TRAIN_ARGS    extra arguments for scripts/train_vortex.py (e.g. "--set training.epochs=2")
#   EVAL_ARGS     extra arguments for scripts/evaluate_vortex.py (e.g. "--quick")
#   FINETUNE_CONFIG  long-horizon fine-tune config (default: configs/vortex_gino_finetune.yaml)
#   FT_DIR        fine-tune output directory                               (default: ${RUN_DIR}_finetune)
#   SKIP_FINETUNE=1  stop after the main training + evaluation
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
RAW_ROOT="${RAW_ROOT:-datagen_code/training_data}"
DATA_ROOT="${DATA_ROOT:-processed_data/vortex_rings_v2}"
CONFIG="${CONFIG:-configs/vortex_gino_full.yaml}"
RUN_DIR="${RUN_DIR:-runs/vortex_gino_full}"
FINETUNE_CONFIG="${FINETUNE_CONFIG:-configs/vortex_gino_finetune.yaml}"
FT_DIR="${FT_DIR:-${RUN_DIR}_finetune}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8      # deterministic cuBLAS (checkpointed rollouts recompute exactly)
export PYTHONUNBUFFERED=1

echo "== [0/6] environment"
"$PYTHON" - <<'EOF'
import torch, neuralop
print(f"torch {torch.__version__}, neuralop {neuralop.__version__}, CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GiB, compute capability {p.major}.{p.minor}")
    x = torch.randn(64, 64, device="cuda"); (x @ x).sum().item()   # fails early if the CUDA build lacks this GPU
else:
    raise SystemExit("No CUDA GPU visible: install a CUDA build of torch that supports your GPU.")
EOF

echo "== [1/6] build lossless archives from $RAW_ROOT -> $DATA_ROOT (skips cases already exported)"
"$PYTHON" scripts/build_vortex_dataset.py --raw-root "$RAW_ROOT" --out "$DATA_ROOT"

if [[ "${SKIP_TESTS:-0}" != "1" ]]; then
    echo "== [2/6] unit tests (CPU)"
    CUDA_VISIBLE_DEVICES="" "$PYTHON" -m pytest -q -p no:cacheprovider tests/test_vortex_operator.py tests/test_vortex_data.py
fi

echo "== [3/6] train ($CONFIG -> $RUN_DIR)"
mkdir -p "$RUN_DIR"
resume_args=()
if [[ "${RESUME:-0}" == "1" && -f "$RUN_DIR/last_model.pt" ]]; then
    resume_args=(--resume "$RUN_DIR/last_model.pt")
    echo "   resuming from $RUN_DIR/last_model.pt"
fi
# shellcheck disable=SC2086
"$PYTHON" -W ignore scripts/train_vortex.py --config "$CONFIG" \
    --set "data.root=$DATA_ROOT" --set "training.run_dir=$RUN_DIR" "${resume_args[@]}" ${TRAIN_ARGS:-} \
    2>&1 | tee -a "$RUN_DIR/train.log"

echo "== [4/6] evaluate $RUN_DIR/best_model.pt (val + test cases, 180-step rollouts, plots)"
# shellcheck disable=SC2086
"$PYTHON" -W ignore scripts/evaluate_vortex.py --checkpoint "$RUN_DIR/best_model.pt" \
    --data-root "$DATA_ROOT" --out "$RUN_DIR/evaluation" ${EVAL_ARGS:-} \
    2>&1 | tee "$RUN_DIR/evaluation.log"

FINAL_DIR="$RUN_DIR"
if [[ "${SKIP_FINETUNE:-0}" != "1" ]]; then
    echo "== [5/6] long-horizon fine-tune ($FINETUNE_CONFIG, init from $RUN_DIR/best_model.pt -> $FT_DIR)"
    # rotation augmentation about the ring axis, noise on rollout-window starts, sum(Gamma) projection,
    # rollout windows up to 10 steps, checkpoint selection on long-horizon shape metrics
    mkdir -p "$FT_DIR"
    # shellcheck disable=SC2086
    "$PYTHON" -W ignore scripts/train_vortex.py --config "$FINETUNE_CONFIG" --init "$RUN_DIR/best_model.pt" \
        --set "data.root=$DATA_ROOT" --set "training.run_dir=$FT_DIR" ${FT_ARGS:-} \
        2>&1 | tee -a "$FT_DIR/train.log"
    # shellcheck disable=SC2086
    "$PYTHON" -W ignore scripts/evaluate_vortex.py --checkpoint "$FT_DIR/best_model.pt" \
        --data-root "$DATA_ROOT" --out "$FT_DIR/evaluation" ${EVAL_ARGS:-} \
        2>&1 | tee "$FT_DIR/evaluation.log"
    FINAL_DIR="$FT_DIR"
fi

echo "== [6/6] paper figures ($FINAL_DIR/paper_figures)"
compare_args=()
if [[ "$FINAL_DIR" != "$RUN_DIR" ]]; then
    compare_args=(--compare "main training=$RUN_DIR/evaluation" "fine-tuned=$FINAL_DIR/evaluation")
fi
"$PYTHON" -W ignore scripts/make_paper_figures.py --eval-dir "$FINAL_DIR/evaluation" \
    --out "$FINAL_DIR/paper_figures" "${compare_args[@]}"

echo
echo "Done. Final model: $FINAL_DIR/best_model.pt"
echo "  summary : $FINAL_DIR/evaluation/summary.md  (plain-language metric definitions included)"
echo "  per case: $FINAL_DIR/evaluation/summary.csv, $FINAL_DIR/evaluation/metrics.json"
echo "  plots   : $FINAL_DIR/evaluation/plots/  (diagnostic plots)"
echo "  paper   : $FINAL_DIR/paper_figures/     (fig1-6, figS1-S2 as PDF+PNG with captions, table1)"
