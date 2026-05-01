"""
MODULE 8 — Inference / Reranking (AiZynthFinder edition)
==========================================================
Hỗ trợ 3 chế độ so sánh cho paper chứng minh 3D embedding:

    1. Baseline      — prior-sorted (AiZynthFinder output)
    2. Reranker      — MLP với đầy đủ 11 features (gồm 3D: f5,f6,f7,f8,f11)
    3. RerankerNo3D  — MLP với 11 features nhưng zero hoá 3D features
                       (f5,f6,f7,f8,f11 = 0) → ablation study

So sánh No3D vs 3D cho thấy đóng góp thuần tuý của 3D embedding.

Public API:
    # Single product — full 3D
    reranker = Reranker(feature_extractor, model)
    ranked, scores = reranker.rerank(product_smiles, candidates)

    # Ablation — no 3D
    reranker_no3d = RerankerNo3D(feature_extractor, model_no3d)
    ranked, scores = reranker_no3d.rerank(product_smiles, candidates)

    # Triple comparison (dùng cho paper)
    cmp = TripleComparison(reranker_no3d, reranker_3d)
    result = cmp.compare(products_with_candidates, ground_truths)
    print(result.summary())
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Indices của 3D features trong vector 11 chiều (0-based)
# f5=4, f6=5, f7=6, f8=7, f11=10
_3D_FEATURE_INDICES = [4, 5, 6, 7, 10]

# Type alias
AiZynCandidate = Dict[str, object]


# ---------------------------------------------------------------------------
# Base Reranker
# ---------------------------------------------------------------------------

class Reranker:
    """
    Reranks AiZynthFinder candidates dùng trained MLP scorer.

    Đây là reranker ĐẦY ĐỦ: sử dụng tất cả 11 features bao gồm
    3D embedding features (f5,f6,f7,f8,f11).

    Args:
        feature_extractor: FeatureExtractor instance (từ features.py).
        model:             Trained RankerMLP instance.
        name:              Tên để nhận diện trong output (mặc định "Reranker-3D").
    """

    def __init__(
        self,
        feature_extractor,
        model,
        name: str = "Reranker-3D",
    ) -> None:
        self.extractor = feature_extractor
        self.model = model
        self.name = name

    # ------------------------------------------------------------------
    # Hook để subclass can thiệp features (trước khi score)
    # ------------------------------------------------------------------

    def _postprocess_features(self, feature_matrix: np.ndarray) -> np.ndarray:
        """
        Override trong subclass để biến đổi feature matrix trước khi
        đưa vào MLP. Mặc định: không làm gì (pass-through).

        Args:
            feature_matrix: shape (N, FEATURE_DIM)

        Returns:
            shape (N, FEATURE_DIM)
        """
        return feature_matrix

    # ------------------------------------------------------------------
    # Core reranking logic
    # ------------------------------------------------------------------

    def rerank(
        self,
        product_smiles: str,
        candidates: List[AiZynCandidate],
    ) -> Tuple[List[AiZynCandidate], np.ndarray]:
        """
        Rerank candidates cho một product.

        Args:
            product_smiles: Canonical product SMILES.
            candidates:     [{"smiles": str, "prior": float}, …]

        Returns:
            (ranked_candidates, scores) — sorted by MLP score DESC.
        """
        if not candidates:
            logger.warning("[%s] No candidates for: %s", self.name, product_smiles)
            return [], np.array([], dtype=np.float32)

        # Step 1: Sort by prior DESC → assign rank
        sorted_cands = sorted(
            candidates, key=lambda c: float(c["prior"]), reverse=True
        )
        cand_smiles = [str(c["smiles"]) for c in sorted_cands]
        cand_priors = [float(c["prior"]) for c in sorted_cands]
        ranks = list(range(len(sorted_cands)))

        # Step 2: Batch extract features (một UniMol pass duy nhất)
        feature_matrix = self.extractor.extract_features_batch(
            product_smiles=product_smiles,
            candidates=cand_smiles,
            log_probs=cand_priors,
            ranks=ranks,
        )
        # shape: (N, 11)

        # Step 3: Hook cho subclass (e.g., zero hoá 3D features)
        feature_matrix = self._postprocess_features(feature_matrix)

        # Step 4: Score với MLP
        scores = self.model.score_numpy(feature_matrix)  # (N,)

        # Step 5: Sort by score DESC
        order = np.argsort(scores)[::-1]
        ranked_candidates = [sorted_cands[i] for i in order]
        ranked_scores = scores[order]

        return ranked_candidates, ranked_scores

    # ------------------------------------------------------------------
    # Batch API
    # ------------------------------------------------------------------

    def rerank_batch(
        self,
        products_with_candidates: List[Tuple[str, List[AiZynCandidate]]],
    ) -> List[Tuple[List[AiZynCandidate], np.ndarray]]:
        """
        Rerank candidates cho nhiều products.

        Returns:
            List of (ranked_candidates, scores) aligned với input.
        """
        results = []
        n = len(products_with_candidates)

        for i, (product_smi, candidates) in enumerate(products_with_candidates):
            logger.debug(
                "[%s] [%d/%d] Reranking: %s", self.name, i + 1, n, product_smi
            )
            ranked, scores = self.rerank(product_smi, candidates)
            results.append((ranked, scores))

        return results

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def top_k(
        self,
        product_smiles: str,
        candidates: List[AiZynCandidate],
        k: int = 1,
    ) -> List[AiZynCandidate]:
        """Top-k reranked candidates."""
        ranked, _ = self.rerank(product_smiles, candidates)
        return ranked[:k]

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"


# ---------------------------------------------------------------------------
# Reranker No-3D (Ablation)
# ---------------------------------------------------------------------------

class RerankerNo3D(Reranker):
    """
    Reranker ABLATION: zero hoá tất cả 3D embedding features trước khi
    đưa vào MLP.

    Features bị zero hoá (indices 0-based trong vector 11 chiều):
        f5  (idx=4) — atom_set_similarity
        f6  (idx=5) — reaction_distance
        f7  (idx=6) — cosine_mean
        f8  (idx=7) — cosine_reaction_vec
        f11 (idx=10) — reaction_vec_norm

    Mục đích: cho phép so sánh công bằng giữa:
        • RerankerNo3D  — MLP được train trên 6 features 2D
        • Reranker (3D) — MLP được train trên đủ 11 features

    QUAN TRỌNG: RerankerNo3D phải dùng model được train RIÊNG
    (train với 3D features bị zero), không dùng chung model với Reranker-3D.
    Xem phần ghi chú bên dưới.

    Args:
        feature_extractor: FeatureExtractor instance.
        model:             RankerMLP được train với 3D features zeroed.
        name:              Tên để nhận diện (mặc định "Reranker-No3D").
    """

    def __init__(
        self,
        feature_extractor,
        model,
        name: str = "Reranker-No3D",
        zeroed_indices: Optional[List[int]] = None,
    ) -> None:
        super().__init__(feature_extractor, model, name=name)
        # Cho phép custom indices để linh hoạt ablation
        self._zeroed_indices = (
            zeroed_indices if zeroed_indices is not None else _3D_FEATURE_INDICES
        )
        logger.info(
            "[%s] 3D features zeroed at indices: %s — %s",
            self.name,
            self._zeroed_indices,
            [f"f{i+1}" for i in self._zeroed_indices],
        )

    def _postprocess_features(self, feature_matrix: np.ndarray) -> np.ndarray:
        """Zero hoá các 3D feature columns trước khi score."""
        fm = feature_matrix.copy()
        for idx in self._zeroed_indices:
            if idx < fm.shape[1]:
                fm[:, idx] = 0.0
        return fm

    @property
    def zeroed_feature_names(self) -> List[str]:
        """Tên các features đang bị zero hoá."""
        names = [
            "prior_or_log_prob", "rank_in_beam_scaled",
            "morgan_similarity", "atom_count_penalty",
            "atom_set_similarity", "reaction_distance",
            "cosine_mean", "cosine_reaction_vec",
            "n_fragments", "heavy_atom_ratio", "reaction_vec_norm",
        ]
        return [
            names[i] if i < len(names) else f"f{i+1}"
            for i in self._zeroed_indices
        ]


# ---------------------------------------------------------------------------
# Baseline (prior-sorted, không rerank)
# ---------------------------------------------------------------------------

class BaselineRanker:
    """
    Baseline thuần tuý: trả candidates theo prior DESC (AiZynthFinder output).
    Không dùng MLP, không dùng features.

    Dùng để so sánh với RerankerNo3D và Reranker trong paper.
    """

    name: str = "Baseline-Prior"

    def rerank(
        self,
        product_smiles: str,
        candidates: List[AiZynCandidate],
    ) -> Tuple[List[AiZynCandidate], np.ndarray]:
        """
        Sắp xếp candidates theo prior DESC — đây là output gốc của AiZynthFinder.
        """
        if not candidates:
            return [], np.array([], dtype=np.float32)

        sorted_cands = sorted(
            candidates, key=lambda c: float(c["prior"]), reverse=True
        )
        scores = np.array(
            [float(c["prior"]) for c in sorted_cands], dtype=np.float32
        )
        return sorted_cands, scores

    def rerank_batch(
        self,
        products_with_candidates: List[Tuple[str, List[AiZynCandidate]]],
    ) -> List[Tuple[List[AiZynCandidate], np.ndarray]]:
        return [self.rerank(p, cands) for p, cands in products_with_candidates]

    def top_k(
        self,
        product_smiles: str,
        candidates: List[AiZynCandidate],
        k: int = 1,
    ) -> List[AiZynCandidate]:
        ranked, _ = self.rerank(product_smiles, candidates)
        return ranked[:k]

    def __repr__(self) -> str:
        return f"BaselineRanker(name={self.name!r})"


# ---------------------------------------------------------------------------
# Result dataclass cho triple comparison
# ---------------------------------------------------------------------------

@dataclass
class EvaluationResult3Way:
    """
    Kết quả so sánh 3 chiều: Baseline / No-3D Reranker / 3D Reranker.

    Dùng để trình bày trong paper với format bảng rõ ràng.
    """

    ks: List[int]
    n_products: int

    # Top-k accuracy
    baseline_accuracy: Dict[int, float] = field(default_factory=dict)
    no3d_accuracy: Dict[int, float] = field(default_factory=dict)
    full3d_accuracy: Dict[int, float] = field(default_factory=dict)

    # MRR
    baseline_mrr: float = 0.0
    no3d_mrr: float = 0.0
    full3d_mrr: float = 0.0

    # Tên hệ thống (để đổi trong paper)
    baseline_name: str = "Baseline (Prior)"
    no3d_name: str = "Rerank (No-3D)"
    full3d_name: str = "Rerank (3D)"

    @property
    def delta_no3d_vs_baseline(self) -> Dict[int, float]:
        return {k: self.no3d_accuracy[k] - self.baseline_accuracy[k] for k in self.ks}

    @property
    def delta_3d_vs_baseline(self) -> Dict[int, float]:
        return {k: self.full3d_accuracy[k] - self.baseline_accuracy[k] for k in self.ks}

    @property
    def delta_3d_vs_no3d(self) -> Dict[int, float]:
        """Đây là con số quan trọng nhất trong paper — đóng góp thuần của 3D."""
        return {k: self.full3d_accuracy[k] - self.no3d_accuracy[k] for k in self.ks}

    @property
    def mrr_delta_no3d_vs_baseline(self) -> float:
        return self.no3d_mrr - self.baseline_mrr

    @property
    def mrr_delta_3d_vs_baseline(self) -> float:
        return self.full3d_mrr - self.baseline_mrr

    @property
    def mrr_delta_3d_vs_no3d(self) -> float:
        """Đóng góp thuần của 3D embedding lên MRR."""
        return self.full3d_mrr - self.no3d_mrr

    def summary(self, latex: bool = False) -> str:
        """
        In bảng so sánh 3 hệ thống.

        Args:
            latex: Nếu True, in thêm bảng LaTeX để paste vào paper.
        """
        col_w = 18
        lines = [
            "=" * 80,
            f"  Three-Way Evaluation Summary  ({self.n_products} products)",
            "=" * 80,
            (
                f"{'k':>4}  "
                f"{self.baseline_name:>{col_w}}  "
                f"{self.no3d_name:>{col_w}}  "
                f"{self.full3d_name:>{col_w}}  "
                f"{'Δ(3D−No3D)':>12}"
            ),
            "-" * 80,
        ]

        for k in self.ks:
            b  = self.baseline_accuracy[k]
            n  = self.no3d_accuracy[k]
            f  = self.full3d_accuracy[k]
            d  = self.delta_3d_vs_no3d[k]
            sign = "+" if d >= 0 else ""
            lines.append(
                f"{k:>4}  "
                f"{b:>{col_w}.4f}  "
                f"{n:>{col_w}.4f}  "
                f"{f:>{col_w}.4f}  "
                f"{sign}{d:>11.4f}"
            )

        lines.append("-" * 80)
        mrr_d = self.mrr_delta_3d_vs_no3d
        mrr_sign = "+" if mrr_d >= 0 else ""
        lines.append(
            f"{'MRR':>4}  "
            f"{self.baseline_mrr:>{col_w}.4f}  "
            f"{self.no3d_mrr:>{col_w}.4f}  "
            f"{self.full3d_mrr:>{col_w}.4f}  "
            f"{mrr_sign}{mrr_d:>11.4f}"
        )
        lines.append("=" * 80)

        # Highlight thông điệp chính của paper
        lines.append("\n  KEY CLAIM (3D vs No-3D improvement):")
        for k in self.ks:
            d = self.delta_3d_vs_no3d[k]
            rel = d / max(self.no3d_accuracy[k], 1e-9) * 100
            lines.append(
                f"    Top-{k:<2}: {'+' if d>=0 else ''}{d:.4f} "
                f"({'+' if d>=0 else ''}{rel:.1f}% relative)"
            )
        lines.append(
            f"    MRR  : {'+' if mrr_d>=0 else ''}{mrr_d:.4f} "
            f"({'+' if mrr_d>=0 else ''}"
            f"{mrr_d / max(self.no3d_mrr, 1e-9) * 100:.1f}% relative)"
        )

        text = "\n".join(lines)

        if latex:
            text += "\n\n" + self._to_latex()

        return text

    def _to_latex(self) -> str:
        """Sinh LaTeX table để paste thẳng vào paper."""
        rows = []
        header = (
            r"\begin{table}[h]" "\n"
            r"\centering" "\n"
            r"\caption{Retrosynthesis reranking results. "
            r"$\Delta$ denotes improvement of 3D over No-3D reranker.}" "\n"
            r"\label{tab:reranking_results}" "\n"
            r"\begin{tabular}{lcccccc}" "\n"
            r"\toprule" "\n"
            r"Method & Top-1 & Top-3 & Top-5 & Top-10 & MRR \\" "\n"
            r"\midrule"
        )
        rows.append(header)

        def _fmt(d: Dict[int, float]) -> str:
            vals = []
            for k in [1, 3, 5, 10]:
                vals.append(f"{d.get(k, 0.0):.4f}" if k in d else "--")
            return " & ".join(vals)

        rows.append(
            f"{self.baseline_name} & {_fmt(self.baseline_accuracy)} "
            f"& {self.baseline_mrr:.4f} \\\\"
        )
        rows.append(
            f"{self.no3d_name} & {_fmt(self.no3d_accuracy)} "
            f"& {self.no3d_mrr:.4f} \\\\"
        )
        rows.append(r"\midrule")
        rows.append(
            f"{self.full3d_name} & {_fmt(self.full3d_accuracy)} "
            f"& {self.full3d_mrr:.4f} \\\\"
        )
        rows.append(r"\bottomrule")
        rows.append(r"\end{tabular}")
        rows.append(r"\end{table}")
        return "\n".join(rows)


# ---------------------------------------------------------------------------
# TripleComparison — orchestrator chính cho paper
# ---------------------------------------------------------------------------

class TripleComparison:
    """
    So sánh 3 hệ thống trên cùng một tập dữ liệu:
        1. Baseline (prior-sorted)
        2. Reranker No-3D (MLP không có 3D features)
        3. Reranker 3D (MLP đầy đủ 11 features)

    Đây là class chính dùng trong pipeline inference của paper.

    Args:
        reranker_no3d:  RerankerNo3D instance.
        reranker_3d:    Reranker instance (full 3D).
        ks:             k values cho top-k accuracy.
    """

    def __init__(
        self,
        reranker_no3d: RerankerNo3D,
        reranker_3d: Reranker,
        ks: Optional[List[int]] = None,
    ) -> None:
        self.baseline = BaselineRanker()
        self.no3d = reranker_no3d
        self.full3d = reranker_3d
        self.ks = ks or [1, 3, 5, 10]

    def compare(
        self,
        products_with_candidates: List[Tuple[str, List[AiZynCandidate]]],
        ground_truths: List[str],
        output_csv: Optional[str] = None,
    ) -> EvaluationResult3Way:
        """
        Chạy cả 3 hệ thống và trả về EvaluationResult3Way.

        Args:
            products_with_candidates: List of (product_smi, candidates).
            ground_truths:            Ground-truth reactant SMILES, aligned.
            output_csv:               Optional path để save CSV chi tiết.

        Returns:
            EvaluationResult3Way với đầy đủ metrics.
        """
        from rerank.evaluate import (
            top_k_accuracy,
            mean_reciprocal_rank,
            _is_match,
        )

        n = len(products_with_candidates)
        logger.info("TripleComparison: evaluating %d products …", n)

        # ── Chạy cả 3 hệ thống ──────────────────────────────────────
        logger.info("  [1/3] Baseline (prior-sorted) …")
        baseline_results = self.baseline.rerank_batch(products_with_candidates)

        logger.info("  [2/3] Reranker No-3D …")
        no3d_results = self.no3d.rerank_batch(products_with_candidates)

        logger.info("  [3/3] Reranker 3D …")
        full3d_results = self.full3d.rerank_batch(products_with_candidates)

        # ── Trích xuất candidate list theo thứ tự ────────────────────
        def _to_smiles_list(
            results: List[Tuple[List[AiZynCandidate], np.ndarray]]
        ) -> List[List[str]]:
            return [[str(c["smiles"]) for c in ranked] for ranked, _ in results]

        baseline_lists = _to_smiles_list(baseline_results)
        no3d_lists     = _to_smiles_list(no3d_results)
        full3d_lists   = _to_smiles_list(full3d_results)

        # ── Tính metrics ──────────────────────────────────────────────
        result = EvaluationResult3Way(
            ks=self.ks,
            n_products=n,
            baseline_name=self.baseline.name,
            no3d_name=self.no3d.name,
            full3d_name=self.full3d.name,
        )

        for k in self.ks:
            result.baseline_accuracy[k] = top_k_accuracy(
                ground_truths, baseline_lists, k
            )
            result.no3d_accuracy[k] = top_k_accuracy(
                ground_truths, no3d_lists, k
            )
            result.full3d_accuracy[k] = top_k_accuracy(
                ground_truths, full3d_lists, k
            )

        result.baseline_mrr = mean_reciprocal_rank(ground_truths, baseline_lists)
        result.no3d_mrr     = mean_reciprocal_rank(ground_truths, no3d_lists)
        result.full3d_mrr   = mean_reciprocal_rank(ground_truths, full3d_lists)

        # ── Log summary ───────────────────────────────────────────────
        print(result.summary())

        # ── Optional CSV export ───────────────────────────────────────
        if output_csv:
            self._save_csv(
                result, output_csv,
                products_with_candidates, ground_truths,
                baseline_lists, no3d_lists, full3d_lists,
            )

        return result

    def _save_csv(
        self,
        result: EvaluationResult3Way,
        path: str,
        products_with_candidates,
        ground_truths,
        baseline_lists,
        no3d_lists,
        full3d_lists,
    ) -> None:
        """Export CSV với per-product hit/miss cho cả 3 hệ thống."""
        try:
            import pandas as pd
        except ImportError:
            logger.warning("pandas not installed — skipping CSV export.")
            return

        from rerank.evaluate import _is_match

        rows = []
        for i, ((product, _), gt) in enumerate(
            zip(products_with_candidates, ground_truths)
        ):
            row: Dict = {"product_smiles": product, "ground_truth": gt}
            for k in self.ks:
                row[f"baseline_hit@{k}"] = int(
                    any(_is_match(c, gt) for c in baseline_lists[i][:k])
                )
                row[f"no3d_hit@{k}"] = int(
                    any(_is_match(c, gt) for c in no3d_lists[i][:k])
                )
                row[f"full3d_hit@{k}"] = int(
                    any(_is_match(c, gt) for c in full3d_lists[i][:k])
                )

            # Per-product reciprocal rank
            for prefix, cands in [
                ("baseline", baseline_lists[i]),
                ("no3d",     no3d_lists[i]),
                ("full3d",   full3d_lists[i]),
            ]:
                rr = 0.0
                for rank, cand in enumerate(cands, start=1):
                    if _is_match(cand, gt):
                        rr = 1.0 / rank
                        break
                row[f"{prefix}_rr"] = rr

            rows.append(row)

        df = pd.DataFrame(rows)
        df.to_csv(path, index=False)
        logger.info("Per-product results saved to %s", path)