# Retrosynthesis Reranking Pipeline: 2D vs. 3D (Uni-Mol) Ablation Study

This repository implements a machine learning reranking pipeline for retrosynthesis candidate prediction. The core objective is to evaluate the contribution of **Uni-Mol 3D molecular embeddings** over a 2D baseline.

## Project Structure

```
├── data/                       # Contains dataset inputs (e.g., uspto_smiles.csv)
├── modelchem/                  # Config files for AiZynthFinder (e.g., config.yml)
├── outputs/                    # Output directory for cache, models, and results
├── src/                        # Source code
│   ├── rerank/                 # Core reranking modules
│   │   ├── __init__.py
│   │   ├── cached_encoder.py   # Cached Uni-Mol encoder wrapper
│   │   ├── dataset.py          # PyTorch pairwise ranking dataset builder
│   │   ├── embedding_store.py  # Embedding manager
│   │   ├── encoder.py          # Uni-Mol molecular encoder
│   │   ├── evaluate.py         # Evaluation metrics (Accuracy@k and MRR)
│   │   ├── features.py         # Feature extractor (prior, 2D descriptors, 3D embeddings)
│   │   ├── inference.py        # Ablation-specific rerankers (2D vs 3D vs Baseline)
│   │   ├── loss.py             # Pairwise ranking loss function (BPR)
│   │   ├── model.py            # RankerMLP scoring network
│   │   └── trainer.py          # Pairwise ranking training loop
│   ├── build_embedding.py      # Batch Uni-Mol encoder (generates embedding cache)
│   ├── compare_results.py      # Compares 2D vs 3D performance across seeds
│   ├── get_topk.py             # Generates candidate list from USPTO SMILES
│   └── run_experiments.py      # Automates training/eval loops over multiple seeds
├── vastai_setup.sh             # Setup script for cloud (Vast.ai) GPU instances
├── vastai_upload.sh            # Upload script to transfer workspace files to Vast.ai
├── vastai_download.sh          # Download script to retrieve cache/results from Vast.ai
├── vastai_run_embedding.sh     # GPU-accelerated embedding generation script
└── vastai_run_comparison.sh    # Multi-seed training, evaluation, and comparison orchestrator
```

---

## Getting Started

### 1. Environment Setup
To run this pipeline, you need a Python environment with PyTorch, RDKit, and `unimol_tools`.

#### Local / Server Installation
```bash
# Clone the repository and navigate inside it
git clone <repository_url> Retrosynthesis
cd Retrosynthesis

# (Optional) Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Install core dependencies
pip install "numpy<2.0" pandas tqdm rdkit scikit-learn lmdb numba addict omegaconf hydra-core huggingface_hub

# Install unimol_tools bypassing constraints
pip install "unimol_tools==0.1.3" --no-deps
```

#### Vast.ai Cloud GPU Setup (Optional)
If running on a remote Vast.ai instance:
1. Configure `vastai_upload.sh` with your instance IP and SSH Port.
2. Run `bash vastai_upload.sh` to push project files.
3. SSH into the instance and run: `bash vastai_setup.sh`

---

### 2. Place Precomputed Embedding Cache
Since generating conformer coordinates via Uni-Mol is resource-intensive and slow:
1. Obtain the precomputed embedding pickle file: `atom_embeddings.pkl`.
2. Create the `outputs/` directory (if it does not exist) and place the file inside it:
   ```
   outputs/atom_embeddings.pkl
   ```

---

### 3. Run Training and Evaluation Comparison
The comparison experiment trains two scoring models (2D vs. 3D with Uni-Mol embeddings) over multiple seeds (e.g., 42, 43, 44), evaluates them, and aggregates the results.

You can run the pipeline in two modes:

#### A. Fast Mode (Using Dataset Cache - Recommended)
If you already have precomputed dataset cache files (e.g., downloaded from Vast.ai via `vastai_download.sh`), the pipeline can bypass the slow pair-building and coordinate embedding extraction.

1. **Verify Cache Files**:
   Ensure that the precomputed dataset pickle files are placed in:
   ```
   outputs/dataset_cache/dataset_*.pkl
   ```
   *(These lightweight files contain ready-to-train pairwise feature matrices, roughly 20-25MB per seed)*.

2. **Run the Script**:
   Execute the orchestrator. It will automatically detect the cache, log `Cache hit`, and run the training/evaluation loops in **less than 1 minute** on your local machine:
   ```bash
   bash vastai_run_comparison.sh
   ```

#### B. Full Rebuild Mode (No Cache / From Scratch)
If you want to completely rebuild the dataset pairs from scratch (e.g., if you changed the negative mining strategy, added new features, or changed the dataset split ratios):

1. **Prepare Raw Data**:
   Ensure both the raw `outputs/rerank_dataset.jsonl` and the large `outputs/atom_embeddings.pkl` (~18.9GB) are present in the `outputs/` folder.

2. **Force Rebuild**:
   To bypass the cache, run the experiment scripts with the `--no_cache` flag, or simply delete/rename the local `outputs/dataset_cache` folder. 
   
   To edit the comparison script to force a rebuild on all runs, add `--no_cache` to the `run_experiments.py` command arguments in `vastai_run_comparison.sh`:
   ```bash
   python src/run_experiments.py \
       --jsonl outputs/rerank_dataset.jsonl \
       --cache outputs/atom_embeddings.pkl \
       --feature_mode 2d+prior \
       --seeds $SEEDS \
       --no_cache \
       ...
   ```
   *Note: Rebuilding from scratch takes approximately **8 minutes** as it parses all candidates, extracts physical structures, and constructs pair-wise tensors.*

---

### 4. Comparing the Ablation Results
To manually print the final comparison table showing Top-1, Top-3, Top-5, Top-10 accuracies, MRR, and relative improvement:

```bash
python src/compare_results.py
```

This will print an ASCII table summarizing the performance:
```
================================================================================
               2D vs 3D RETROSYNTHESIS RERANKING COMPARISON
================================================================================
Metric     | Baseline     | 2D+Prior Model     | 3D+Prior Model (UniMol)  | Delta (3D - 2D)
--------------------------------------------------------------------------------
TOP1       | 0.5050       | 0.5350 ± 0.0020    | 0.5620 ± 0.0015          | +0.0270
TOP3       | 0.7320       | 0.7450 ± 0.0018    | 0.7780 ± 0.0011          | +0.0330
...
MRR        | 0.6321       | 0.6550 ± 0.0014    | 0.6912 ± 0.0009          | +0.0362
================================================================================
```

---

### Optional: Generating Embedding Cache from Scratch
If you wish to re-encode the SMILES dataset from scratch using a GPU:
```bash
python src/build_embedding.py \
    --jsonl   outputs/rerank_dataset.jsonl \
    --output  outputs/atom_embeddings.pkl  \
    --batch   128                          \
    --device  cuda                         \
    --fail_log outputs/failed_smiles.txt
```
