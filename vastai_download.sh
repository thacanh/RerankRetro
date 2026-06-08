# !/bin/bash

# Download kết quả và dataset cache về LOCAL sau khi chạy
# xong trên VastAI. Chạy trên máy LOCAL (Windows: Git Bash)

# Sau khi download xong, có thể chạy training ngay trên máy:
# python src/run_experiments.py ...
# (Dataset cache giúp skip phần building pairs tốn ~8 phút)


VAST_IP="ssh1.vast.ai"
VAST_PORT="14773"
REMOTE_DIR="/workspace/Retrosynthesis"
LOCAL_DIR="$(pwd)"

echo "============================================================"
echo " Downloading outputs + dataset cache from VastAI"
echo "============================================================"
echo "Source: root@${VAST_IP}:${REMOTE_DIR}/outputs"
echo "Target: ${LOCAL_DIR}/outputs"
echo ""

# Download dataset cache (feature vectors đã tính sẵn, ~30-100MB)
# Đây là thứ quan trọng nhất — cho phép chạy training trên máy local
# mà không cần file embeddings 18.9GB
echo "[1/2] Downloading dataset cache (feature pairs, small files)..."
ssh -i ~/.ssh/id_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -p $VAST_PORT root@$VAST_IP \
    "tar -czf - -C ${REMOTE_DIR} outputs/dataset_cache" \
    | tar -xzf - -C "${LOCAL_DIR}/"

# echo ""
# echo "[2/2] Downloading experiment results (models, metrics, CSV)..."
# ssh -i ~/.ssh/id_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
# p $VAST_PORT root@$VAST_IP \
# "tar --exclude='outputs/atom_embeddings.pkl' \
# exclude='outputs/rerank_dataset.jsonl' \
# exclude='outputs/dataset_cache' \
# czf - -C ${REMOTE_DIR} outputs" \
# | tar -xzf - -C "${LOCAL_DIR}/"

echo ""
echo "============================================================"
echo " [OK] Download complete!"
echo "============================================================"

# Kiểm tra dataset cache
CACHE_DIR="${LOCAL_DIR}/outputs/dataset_cache"
if [ -d "$CACHE_DIR" ]; then
    N=$(ls "$CACHE_DIR"/*.pkl 2>/dev/null | wc -l)
    echo " Dataset cache files: $N .pkl files"
    du -sh "$CACHE_DIR"
else
    echo " WARNING: dataset_cache not found (chạy vastai_run_comparison.sh truoc)"
fi

echo ""
echo " De train tren may local, chay:"
echo "   bash vastai_run_comparison.sh"
echo " (Se tu load dataset cache, skip phan building pairs)"
