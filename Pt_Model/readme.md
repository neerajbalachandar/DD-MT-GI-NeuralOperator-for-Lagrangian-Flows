python scripts/preprocess.py

python scripts/train.py --config configs/default.yaml

python scripts/train.py --config configs/default.yaml --set training.use_rollout_loss=true --set training.rollout_weight=1.0 --set training.rollout_horizon_max=16 --set training.rollout_horizon_schedule='[1, 2, 4, 8, 16]'

python scripts/evaluate.py --config configs/default.yaml --set evaluation.checkpoint=runs/baseline/best_model.pt