# !/bin/bash

# Run Embedding on VastAI
# Runs build_embedding.py with optimal settings for RTX 3060


set -e

WORKSPACE="/workspace/Retrosynthesis"
cd "$WORKSPACE"

echo "=========================================="
echo "  Starting UniMol Embedding Computation"
echo "  Device: GTX 1660 Super 6GB VRAM"
echo "  Batch size: 32 (tuned for 6GB VRAM)"
echo "=========================================="

# Check GPU memory before starting
python -c "
import torch
if torch.cuda.is_available():
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM Total: {total:.1f} GB')
else:
    print('WARNING: CUDA not available, running on CPU (very slow!)')
"

echo ""
echo "Running build_embedding.py..."
echo "------------------------------------------"

python src/build_embedding.py \
    --jsonl   outputs/rerank_dataset.jsonl \
    --output  outputs/atom_embeddings.pkl  \
    --batch   128                          \
    --device  cuda                         \
    --fail_log outputs/failed_smiles.txt

echo ""
echo "=========================================="
echo "  [OK] Embedding DONE!"
echo "  Output: outputs/atom_embeddings.pkl"
echo "  Checking file size..."
ls -lh outputs/atom_embeddings.pkl
echo "=========================================="

# Also run a quick validation
python -c "
import pickle, numpy as np
with open('outputs/atom_embeddings.pkl', 'rb') as f:
    cache = pickle.load(f)
total = len(cache)
valid = sum(1 for v in cache.values() if v is not None)
print(f'Cache entries: {total}')
print(f'Valid embeddings: {valid}')
print(f'Failed (None): {total - valid}')
if valid > 0:
    # Sample one
    sample_emb = next(v for v in cache.values() if v is not None)
    print(f'Sample embedding shape: {sample_emb.shape}')
    print(f'Sample embedding dtype: {sample_emb.dtype}')
"
