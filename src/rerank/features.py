"""
MODULE 3 — Feature Extraction (v2 — clean ablation)
======================================================
Tách feature vector thành 2 mode hoàn toàn độc lập:

  MODE '2d'  (FEATURE_DIM_2D = 5):
      f1  = prior                         (AiZynth score)
      f3  = morgan_fingerprint_similarity  (2D Tanimoto)
      f4  = atom_count_penalty             (2D structural)
      f9  = number_of_fragments            (structural)
      f10 = heavy_atom_ratio               (structural)

  MODE '3d'  (FEATURE_DIM_3D = 10):
      f1  = prior
      f3  = morgan_fingerprint_similarity
      f4  = atom_count_penalty
      f5  = atom_set_similarity  (UniMol 3D)
      f6  = reaction_distance    (UniMol 3D)
      f7  = cosine_mean          (UniMol 3D)
      f8  = cosine_reaction_vec  (UniMol 3D)
      f9  = number_of_fragments
      f10 = heavy_atom_ratio
      f11 = reaction_vec_norm    (UniMol 3D)

f2 (rank) bị loại hoàn toàn — rank tương quan trực tiếp với prior → leakage.

So sánh công bằng 2D vs 3D:
  - Train model_2d  trên feature_mode='2d'  → không dùng UniMol
  - Train model_3d  trên feature_mode='3d'  → dùng UniMol embeddings
  - Δ(3D − 2D) = đóng góp thuần của 3D embedding
"""

from __future__ import annotations

import logging
from typing import List, Literal, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Legacy constant (kept for backward compat) — dùng FEATURE_DIM_2D / FEATURE_DIM_3D
FEATURE_DIM = 10   # default = full 3D mode

FEATURE_DIM_2D = 5   # [prior, morgan, atom_count, n_frags, heavy_atom_ratio]
FEATURE_DIM_3D = 10  # 2D features + 5 UniMol 3D features

FEATURE_NAMES_2D = [
    "prior_or_log_prob",   # f1
    "morgan_similarity",   # f3
    "atom_count_penalty",  # f4
    "n_fragments",         # f9
    "heavy_atom_ratio",    # f10
]

FEATURE_NAMES_3D = [
    "prior_or_log_prob",   # f1
    "morgan_similarity",   # f3
    "atom_count_penalty",  # f4
    "atom_set_similarity", # f5 (UniMol)
    "reaction_distance",   # f6 (UniMol)
    "cosine_mean",         # f7 (UniMol)
    "cosine_reaction_vec", # f8 (UniMol)
    "n_fragments",         # f9
    "heavy_atom_ratio",    # f10
    "reaction_vec_norm",   # f11 (UniMol)
]

# Keep old name for backward compat
FEATURE_NAMES = FEATURE_NAMES_3D

# Deprecated — kept for backward compat only
DISABLE_RANK_FEATURE = True  # rank feature REMOVED — was causing leakage


# ---------------------------------------------------------------------------
# RDKit helpers
# ---------------------------------------------------------------------------

def _morgan_similarity(smiles_a: str, smiles_b: str, radius: int = 2, n_bits: int = 2048) -> float:
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
        mol_a, mol_b = Chem.MolFromSmiles(smiles_a), Chem.MolFromSmiles(smiles_b)
        if mol_a is None or mol_b is None:
            return 0.0
        gen = GetMorganGenerator(radius=radius, fpSize=n_bits)
        fp_a = gen.GetFingerprint(mol_a)
        fp_b = gen.GetFingerprint(mol_b)
        return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))
    except Exception as exc:
        logger.debug("Morgan similarity failed: %s", exc)
        return 0.0


def _atom_count_penalty(product_smiles: str, candidate_smiles: str) -> float:
    try:
        from rdkit import Chem
        mol_p = Chem.MolFromSmiles(product_smiles)
        n_product = mol_p.GetNumHeavyAtoms() if mol_p is not None else 0
        n_candidate = sum(
            Chem.MolFromSmiles(f.strip()).GetNumHeavyAtoms()
            for f in candidate_smiles.split(".")
            if Chem.MolFromSmiles(f.strip()) is not None
        )
        return abs(n_product - n_candidate) / max(n_product, 1)
    except Exception:
        return 1.0


def _heavy_atom_ratio(product_smiles: str, candidate_smiles: str) -> float:
    try:
        from rdkit import Chem
        mol_p = Chem.MolFromSmiles(product_smiles)
        n_product = mol_p.GetNumHeavyAtoms() if mol_p is not None else 0
        if n_product == 0:
            return 1.0
        n_candidate = sum(
            Chem.MolFromSmiles(f.strip()).GetNumHeavyAtoms()
            for f in candidate_smiles.split(".")
            if Chem.MolFromSmiles(f.strip()) is not None
        )
        return n_candidate / n_product
    except Exception:
        return 1.0


# ---------------------------------------------------------------------------
# Atom-level 3D features (AGENT.md DATA SPEC formulas)
# ---------------------------------------------------------------------------

def _atom_set_similarity(prod_emb: np.ndarray, react_emb: np.ndarray) -> float:
    """
    Soft atom-set similarity: mean of per-atom max cosine similarity.

    sim = mean_i( max_j( cosine(prod_atom_i, react_atom_j) ) )

    Uses cosine (L2-normalized dot product) instead of raw dot product
    to ensure values are in [-1, 1] regardless of embedding magnitude.
    """
    if prod_emb.shape[0] == 0 or react_emb.shape[0] == 0:
        return 0.0
    # L2-normalize each atom embedding
    p_norm = prod_emb / (np.linalg.norm(prod_emb, axis=1, keepdims=True) + 1e-10)
    r_norm = react_emb / (np.linalg.norm(react_emb, axis=1, keepdims=True) + 1e-10)
    return float((p_norm @ r_norm.T).max(axis=1).mean())


def _reaction_distance(prod_emb: np.ndarray, react_emb: np.ndarray) -> float:
    """norm(prod.mean(0) - react.mean(0))"""
    if prod_emb.shape[0] == 0 or react_emb.shape[0] == 0:
        return 0.0
    return float(np.linalg.norm(prod_emb.mean(axis=0) - react_emb.mean(axis=0)))


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if na > 1e-10 and nb > 1e-10 else 0.0


# ---------------------------------------------------------------------------
# FIX #6 — embedding quality check
# ---------------------------------------------------------------------------

def _check_embedding(name: str, emb: np.ndarray) -> None:
    """Log a warning when an embedding is all-zero (cache miss indicator)."""
    if emb.std() < 1e-9:
        logger.debug(
            "Zero embedding detected for %s — likely a cache miss. "
            "Features f5,f6,f7,f8,f11 will be 0 for this sample.",
            name,
        )


# ---------------------------------------------------------------------------
# Feature Normalizer (FIX #4)
# ---------------------------------------------------------------------------

class FeatureNormalizer:
    """
    StandardScaler for the 11-dimensional feature vector.

    FIX #4: Without normalization, large-scale features (f6 ≈ [0,50],
    f11 ≈ [0,100+]) dominate gradients and mask small-scale informative
    features (f3, f7 ≈ [0,1]).

    Usage:
        normalizer = FeatureNormalizer()
        normalizer.fit(feature_matrix_2d)   # from training data
        x_norm = normalizer.transform(x)    # at train AND inference time
        normalizer.save("normalizer.npz")
        normalizer = FeatureNormalizer.load("normalizer.npz")

    Clips extreme values to ±clip_sigma to handle outliers.
    """

    def __init__(self, clip_sigma: float = 5.0) -> None:
        self.clip_sigma = clip_sigma
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self._fitted = False

    def fit(self, X: np.ndarray) -> "FeatureNormalizer":
        if X.ndim == 1:
            X = X[np.newaxis, :]
        self.mean_ = X.mean(axis=0).astype(np.float32)
        self.std_ = np.maximum(X.std(axis=0), 1e-6).astype(np.float32)
        self._fitted = True
        logger.info(
            "FeatureNormalizer fitted on %d samples. Mean: %s, Std: %s",
            len(X), self.mean_.round(4), self.std_.round(4),
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")
        X = np.asarray(X, dtype=np.float32)
        was_1d = X.ndim == 1
        if was_1d:
            X = X[np.newaxis, :]
        X_norm = (X - self.mean_) / self.std_
        X_norm = np.clip(X_norm, -self.clip_sigma, self.clip_sigma)
        return X_norm[0] if was_1d else X_norm

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def save(self, path: str) -> None:
        if not self._fitted:
            raise RuntimeError("Normalizer not fitted.")
        np.savez(path, mean=self.mean_, std=self.std_, clip_sigma=[self.clip_sigma])
        logger.info("FeatureNormalizer saved to %s", path)

    @classmethod
    def load(cls, path: str) -> "FeatureNormalizer":
        data = np.load(path)
        norm = cls(clip_sigma=float(data["clip_sigma"][0]))
        norm.mean_ = data["mean"].astype(np.float32)
        norm.std_ = data["std"].astype(np.float32)
        norm._fitted = True
        logger.info("FeatureNormalizer loaded from %s", path)
        return norm

    @property
    def is_fitted(self) -> bool:
        return self._fitted


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class FeatureExtractor:
    """
    Multi-modal feature extractor for (product, candidate) pairs.

    FIXES:
      FIX #3: f2 = rank / max(n_candidates - 1, 1) → [0, 1].
              Set DISABLE_RANK_FEATURE=True in this module to zero it.
      FIX #4: normalizer applied in extract_features_batch() (batch path).
      FIX #6: embedding quality check logs zero-vector warnings.

    Args:
        encoder:         A UniMolEncoder or CachedUniMolEncoder instance.
        embedding_store: Optional EmbeddingStore for product embeddings.
        normalizer:      Optional fitted FeatureNormalizer. If provided,
                         features are normalized before being returned.
    """

    def __init__(
        self,
        encoder,
        embedding_store=None,
        normalizer: Optional[FeatureNormalizer] = None,
        feature_mode: Literal["2d", "3d"] = "3d",
    ) -> None:
        self.encoder = encoder
        self.store = embedding_store
        self.normalizer = normalizer
        self._feature_mode = feature_mode
        if feature_mode not in ("2d", "3d"):
            raise ValueError(f"feature_mode must be '2d' or '3d', got {feature_mode!r}")
        logger.info(
            "FeatureExtractor initialized in mode='%s' (dim=%d)",
            feature_mode,
            FEATURE_DIM_2D if feature_mode == "2d" else FEATURE_DIM_3D,
        )

    # ------------------------------------------------------------------
    # Public API — single candidate
    # ------------------------------------------------------------------

    def extract_features(
        self,
        product_smiles: str,
        candidate_smiles: str,
        log_prob: float,
        rank: int,
        n_candidates: int = 10,
        product_atom_emb: Optional[np.ndarray] = None,
        dataset_idx: Optional[int] = None,
    ) -> np.ndarray:
        """
        Compute the 11-dim feature vector for one candidate.

        For batch extraction (all candidates for one product), prefer
        extract_features_batch() which calls the batched encoder.

        Args:
            n_candidates: Total number of candidates for this product.
                          Used to scale f2 to [0,1].
        """
        prod_emb = self._resolve_product_emb(product_smiles, product_atom_emb, dataset_idx)
        react_emb = self.encoder.encode_atoms_fragments(candidate_smiles)
        _check_embedding(f"product:{product_smiles[:20]}", prod_emb)
        _check_embedding(f"reactant:{candidate_smiles[:20]}", react_emb)
        return self._compute(
            product_smiles, candidate_smiles, log_prob, rank,
            n_candidates, prod_emb, react_emb,
        )

    # ------------------------------------------------------------------
    # Public API — batch (all candidates for one product)
    # ------------------------------------------------------------------

    def extract_features_batch(
        self,
        product_smiles: str,
        candidates: List[str],
        priors: Optional[List[float]] = None,
        log_probs: Optional[List[float]] = None,
        ranks: Optional[List[int]] = None,
        dataset_idx: Optional[int] = None,
    ) -> np.ndarray:
        """
        Extract features for all candidates of one product.

        FIX #3: f2 is now scaled by (len(candidates) - 1) so it lives in [0,1]
                regardless of beam size. This reduces rank leakage magnitude.

        Args:
            product_smiles: Target product SMILES.
            candidates:     List of candidate reactant SMILES strings.
            priors:         AiZynthFinder prior probabilities (preferred).
            log_probs:      Backward-compat alias for priors.
            ranks:          Pre-assigned 0-based ranks. Falls back to loop index.
            dataset_idx:    Optional dataset row index for store-mode.

        Returns:
            np.ndarray of shape (len(candidates), FEATURE_DIM).
        """
        if not candidates:
            return np.zeros((0, FEATURE_DIM), dtype=np.float32)

        values: List[float] = priors if priors is not None else (log_probs or [])
        if len(values) != len(candidates):
            raise ValueError(
                f"Length mismatch: {len(candidates)} candidates but "
                f"{len(values)} prior/log_prob values."
            )

        prod_emb = self._resolve_product_emb(product_smiles, None, dataset_idx)
        _check_embedding(f"product:{product_smiles[:30]}", prod_emb)

        react_embs = self.encoder.encode_atoms_fragments_batch(candidates)

        n_cands = len(candidates)
        features = []
        for i, (cand, prior, react_emb) in enumerate(zip(candidates, values, react_embs)):
            rank = ranks[i] if ranks is not None else i
            fv = self._compute(
                product_smiles, cand, prior, rank, n_cands, prod_emb, react_emb,
            )
            features.append(fv)

        result = np.stack(features, axis=0)

        # FIX #4: apply normalizer on the full batch
        if self.normalizer is not None and self.normalizer.is_fitted:
            result = self.normalizer.transform(result)

        return result

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _compute(
        self,
        product_smiles: str,
        candidate_smiles: str,
        log_prob: float,
        rank: int,
        n_candidates: int,
        prod_emb: np.ndarray,
        react_emb: np.ndarray,
    ) -> np.ndarray:
        """
        Build feature vector. Mode is controlled by self._feature_mode.

        '2d' → 5 dims  [f1, f3, f4, f9, f10] — NO UniMol
        '3d' → 10 dims [f1, f3, f4, f5, f6, f7, f8, f9, f10, f11] — WITH UniMol

        f2 (rank) intentionally removed to prevent prior leakage.
        """
        fragments = [f.strip() for f in candidate_smiles.split(".") if f.strip()]

        f1  = float(log_prob)
        f3  = _morgan_similarity(product_smiles, candidate_smiles)
        f4  = _atom_count_penalty(product_smiles, candidate_smiles)
        f9  = float(len(fragments))
        f10 = _heavy_atom_ratio(product_smiles, candidate_smiles)

        if self._feature_mode == "2d":
            return np.array([f1, f3, f4, f9, f10], dtype=np.float32)

        # --- 3D features (UniMol) ---
        prod_mean = prod_emb.mean(axis=0)
        react_mean = react_emb.mean(axis=0)
        reaction_vec = prod_mean - react_mean

        f5  = _atom_set_similarity(prod_emb, react_emb)
        f6  = _reaction_distance(prod_emb, react_emb)
        f7  = _cosine(prod_mean, react_mean)
        f8  = _cosine(prod_mean, reaction_vec)
        f11 = float(np.linalg.norm(reaction_vec))

        return np.array([f1, f3, f4, f5, f6, f7, f8, f9, f10, f11], dtype=np.float32)

    def _resolve_product_emb(
        self,
        product_smiles: str,
        explicit_emb: Optional[np.ndarray],
        dataset_idx: Optional[int],
    ) -> np.ndarray:
        if explicit_emb is not None:
            emb = np.asarray(explicit_emb, dtype=np.float32)
            return emb[np.newaxis, :] if emb.ndim == 1 else emb

        if self.store is not None and dataset_idx is not None:
            sample = self.store.get_embedding(dataset_idx)
            if sample is not None:
                return sample.product_emb
            logger.debug("dataset_idx=%d not in store; falling back to live encode.", dataset_idx)

        return self.encoder.encode_atoms(product_smiles)


# ---------------------------------------------------------------------------
# Utility: fit FeatureNormalizer from a PairwiseRankingDataset
# ---------------------------------------------------------------------------

def fit_normalizer_from_dataset(dataset) -> FeatureNormalizer:
    """
    Collect all feature vectors from a PairwiseRankingDataset and fit
    a FeatureNormalizer on them.

    Both positive and negative feature vectors are included so the normalizer
    statistics reflect the full feature distribution.

    FIX #4: This must be called BEFORE building the FeatureExtractor for
    inference. Save the result and reload it at inference time.

    Usage:
        dataset = build_pairwise_dataset(...)
        normalizer = fit_normalizer_from_dataset(dataset)
        normalizer.save("outputs/normalizer.npz")

        # Attach to extractor for inference
        extractor = FeatureExtractor(encoder, normalizer=normalizer)
    """
    all_feats = []
    for x_pos, x_neg in dataset:
        all_feats.append(x_pos.numpy())
        all_feats.append(x_neg.numpy())

    X = np.stack(all_feats, axis=0)   # (2 * N_pairs, FEATURE_DIM)
    norm = FeatureNormalizer()
    norm.fit(X)
    logger.info(
        "FeatureNormalizer fitted on %d feature vectors (%d pairs).",
        len(all_feats), len(dataset),
    )
    return norm