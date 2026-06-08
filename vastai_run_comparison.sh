# !/bin/bash

# Retrosynthesis Reranking Comparison: 2D vs 3D (UniMol)
# FAIR COMPARISON: identical hyperparameters, only feature_mode differs

set -e

WORKSPACE="/workspace/Retrosynthesis"
if [ -d "$WORKSPACE" ]; then
    cd "$WORKSPACE"
fi

# Shared hyperparameters (same for both 2D and 3D)
SEEDS="42"
EPOCHS=50
LR=3e-4
HIDDEN="32"
DROPOUT=0.1
WD=1e-3
NEG_MINING=random

echo "=================================================================="
echo " Starting Retrosynthesis Reranking Comparison Experiments"
echo " Config: epochs=$EPOCHS lr=$LR hidden=$HIDDEN dropout=$DROPOUT neg=$NEG_MINING"
echo "=================================================================="
echo "1. Training 2D+Prior Baseline (4 features)..."
echo "------------------------------------------------------------------"
# add '--no_cache \' if want to build from scratch
python src/run_experiments.py \
    --jsonl outputs/rerank_dataset.jsonl \
    --cache outputs/atom_embeddings.pkl \
    --feature_mode 2d+prior \
    --seeds $SEEDS \
    --epochs $EPOCHS \
    --lr $LR \
    --hidden_dims $HIDDEN \
    --dropout $DROPOUT \
    --weight_decay $WD \
    --negative_mining $NEG_MINING \
    --output_dir outputs/exp_2d

echo ""
echo "=================================================================="
echo "2. Training 3D+Prior Model (7 features, with UniMol Embeddings)..."
echo "------------------------------------------------------------------"
# add '--no_cache \' if want to build from scratch
python src/run_experiments.py \
    --jsonl outputs/rerank_dataset.jsonl \
    --cache outputs/atom_embeddings.pkl \
    --feature_mode 3d+prior \
    --seeds $SEEDS \
    --epochs $EPOCHS \
    --lr $LR \
    --hidden_dims $HIDDEN \
    --dropout $DROPOUT \
    --weight_decay $WD \
    --negative_mining $NEG_MINING \
    --output_dir outputs/exp_3d

echo ""
echo "=================================================================="
echo "3. Comparing Results..."
echo "------------------------------------------------------------------"
python src/compare_results.py

echo "Done!"
