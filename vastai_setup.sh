# !/bin/bash

# VastAI Setup Script — UniMol Embedding Computation
# GTX 1660 Super 6GB | CUDA 13.0 | $0.070/hr
# Run this ONCE after connecting to the instance


set -e  # Exit on error

echo "=========================================="
echo "  VastAI Embedding Setup - Starting..."
echo "=========================================="

# 1. System packages
apt-get update -qq
apt-get install -y -qq rsync curl wget unzip python3-pip python3-dev python3-venv

# Ensure python command maps to python3
if ! command -v python &> /dev/null; then
    ln -s /usr/bin/python3 /usr/bin/python
fi

# 2. Python environment
python -m pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA support (compatible with CUDA 12.x hosts)
echo "Installing PyTorch with CUDA support..."
python -m pip install torch --index-url https://download.pytorch.org/whl/cu121

# Core deps
python -m pip install "numpy<2.0" pandas tqdm rdkit

# UniMol Tools (install dependencies manually first, then install unimol_tools bypassing pandas<2.0 constraint)
python -m pip install scikit-learn lmdb numba addict omegaconf hydra-core huggingface_hub
python -m pip install "unimol_tools==0.1.3" --no-deps

# Check CUDA
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"

echo ""
echo "[OK] Setup complete! Ready to encode embeddings."
echo "   Now upload your data and run: bash run_embedding.sh"
