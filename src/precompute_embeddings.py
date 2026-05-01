"""
precompute_embeddings.py
========================
Pre-compute UniMol atom-level embeddings for ALL unique SMILES that appear
in rerank_dataset.jsonl (products + candidate reactants) and save them to
a single .npz cache file.

This lets the training / inference pipeline skip UniMol forward passes
entirely by loading from the cache instead.

Usage:
    python src/precompute_embeddings.py \
        --jsonl  outputs/rerank_dataset.jsonl \
        --output outputs/embeddings_cache.npz \
        --device cpu

Output format (outputs/embeddings_cache.npz):
    smiles    : object array of str,          shape (N,)
    embeddings: object array of np.ndarray,   shape (N,)  — each (n_atoms, 512)

Load with:
    from rerank.cached_encoder import CachedUniMolEncoder
    encoder = CachedUniMolEncoder("outputs/embeddings_cache.npz")
"""

from __future__ import annotations

import argparse
import json
import logging
import os

import numpy as np
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Collect unique SMILES from JSONL
# ---------------------------------------------------------------------------

def collect_unique_smiles(jsonl_path: str) -> list[str]:
    """
    Stream rerank_dataset.jsonl and collect every unique SMILES that will
    need an embedding:
        - product SMILES          (encode_atoms — single molecule)
        - candidate SMILES        (each fragment after splitting by '.')

    Returns a sorted list of unique canonical SMILES strings.
    """
    seen: set[str] = set()

    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for raw in tqdm(fh, desc="Collecting SMILES", unit="line"):
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue

            # Product — single molecule
            product = rec.get("product", "").strip()
            if product:
                seen.add(product)

            # Reactant — may be multi-fragment
            reactant = rec.get("reactant", "").strip()
            for frag in reactant.split("."):
                frag = frag.strip()
                if frag:
                    seen.add(frag)

    unique = sorted(seen)
    log.info("Found %d unique SMILES across products and candidate fragments.", len(unique))
    return unique


# ---------------------------------------------------------------------------
# Encode and save
# ---------------------------------------------------------------------------

def precompute(
    jsonl_path: str,
    output_path: str,
    device: str = "cpu",
    cache_size: int = 8192,
) -> None:
    """
    Encode all unique SMILES with UniMolEncoder and save to .npz.

    Skips SMILES that produce only zero embeddings (invalid molecules).
    """
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "rerank"))

    from rerank.encoder import UniMolEncoder  # type: ignore

    unique_smiles = collect_unique_smiles(jsonl_path)

    encoder = UniMolEncoder(cache_size=cache_size, device=device, use_zero_fallback=True)

    smiles_out:     list[str]        = []
    embeddings_out: list[np.ndarray] = []
    n_skipped = 0

    for smi in tqdm(unique_smiles, desc="Encoding", unit="smiles"):
        emb = encoder.encode_atoms(smi)          # (n_atoms, 512)
        if emb is None or not np.any(emb != 0):
            n_skipped += 1
            continue
        smiles_out.append(smi)
        embeddings_out.append(emb)

    log.info(
        "Encoded %d SMILES successfully, %d skipped (invalid/zero).",
        len(smiles_out), n_skipped,
    )

    # Build object arrays (variable-length embeddings)
    smiles_arr = np.empty(len(smiles_out), dtype=object)
    emb_arr    = np.empty(len(embeddings_out), dtype=object)
    for i, (smi, emb) in enumerate(zip(smiles_out, embeddings_out)):
        smiles_arr[i] = smi
        emb_arr[i]    = emb.astype(np.float32)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.savez(output_path, smiles=smiles_arr, embeddings=emb_arr)
    log.info("Cache saved to %s  (%d entries).", output_path, len(smiles_out))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pre-compute UniMol embeddings for all SMILES in rerank_dataset.jsonl.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--jsonl",  default="outputs/rerank_dataset.jsonl",
                   help="Path to rerank_dataset.jsonl.")
    p.add_argument("--output", default="outputs/embeddings_cache.npz",
                   help="Output .npz cache file path.")
    p.add_argument("--device", default="cpu",
                   help="Device for UniMol ('cpu' or 'cuda').")
    p.add_argument("--cache_size", type=int, default=8192,
                   help="LRU cache size for UniMolEncoder.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    precompute(
        jsonl_path=args.jsonl,
        output_path=args.output,
        device=args.device,
        cache_size=args.cache_size,
    )
