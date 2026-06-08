# !/bin/bash

# Upload data từ LOCAL -> VastAI  (chạy trên máy tính LOCAL)
# Thay VAST_IP và VAST_PORT bằng thông số instance của bạn


VAST_IP="ssh4.vast.ai"    # ← ĐỔI thành IP của instance (hoặc "ssh7.vast.ai" nếu dùng proxy)
VAST_PORT="19475"                 # ← Port SSH: 30468 (hoặc 34593 nếu dùng proxy)
REMOTE_DIR="/workspace/Retrosynthesis"

echo "Uploading project files to VastAI..."
echo "Target: root@${VAST_IP}:${REMOTE_DIR}"

# Nén ở local và truyền trực tiếp qua SSH để giải nén ở remote (tránh dùng SCP bị stalled)
echo "Streaming project files over SSH..."
tar --exclude="src/rerank/__pycache__" \
    --exclude="outputs/*.pkl" \
    --exclude="outputs/*.npz" \
    --exclude="scratch" \
    -czf - \
    src outputs/rerank_dataset.jsonl vastai_setup.sh vastai_run_embedding.sh vastai_run_comparison.sh | \
    ssh -i ~/.ssh/id_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p $VAST_PORT root@$VAST_IP \
    "mkdir -p ${REMOTE_DIR}/outputs ${REMOTE_DIR}/src ${REMOTE_DIR}/data && tar -xzf - -C ${REMOTE_DIR}"

echo ""
echo "[OK] Upload complete!"
echo "   Now SSH into VastAI and run:"
echo "   ssh -p ${VAST_PORT} root@${VAST_IP}"
echo "   cd ${REMOTE_DIR}"
echo "   bash vastai_setup.sh      # chỉ chạy lần đầu"
echo "   bash vastai_run_embedding.sh"
