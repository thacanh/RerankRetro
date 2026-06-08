# !/usr/bin/env python
"""
Retrosynthesis Reranking Pipeline Experiment Runner
===================================================
Automates multi-seed and ablation evaluations.
Saves structured JSON/CSV results and experiment manifests.
"""

import argparse
import json
import logging
import os
import pickle
import time
from datetime import datetime
import numpy as np
import pandas as pd
import torch

from rerank.cached_encoder import CachedUniMolEncoder
from rerank.dataset import build_train_eval_datasets
from rerank.evaluate import evaluate_reranking
from rerank.features import FeatureExtractor, fit_normalizer_from_dataset
from rerank.inference import Reranker
from rerank.model import RankerMLP
from rerank.trainer import RankerTrainer, TrainerConfig

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("run_experiments")


def get_git_commit() -> str:
    """Safely retrieve the current git commit hash."""
    try:
        import subprocess
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def benchmark_latency(reranker: Reranker, eval_pwc: list) -> float:
    """
    Measure inference latency per product (feature extraction + model forward pass).
    Excludes model initialization, dataset loading, and includes a warmup.
    """
    if len(eval_pwc) == 0:
        return 0.0

    # Warmup
    warmup_samples = eval_pwc[:5]
    for prod, cands in warmup_samples:
        _ = reranker.rerank(prod, cands)

    # Limit benchmarking to at most 100 samples for rapid evaluation
    test_samples = eval_pwc[5:105]
    if not test_samples:
        test_samples = eval_pwc  # fallback if eval set is very small

    # torch.cuda.synchronize() if torch.cuda.is_available() else None  # disabled: running on CPU
    start_time = time.perf_counter()

    for prod, cands in test_samples:
        _ = reranker.rerank(prod, cands)

    # torch.cuda.synchronize() if torch.cuda.is_available() else None  # disabled: running on CPU
    end_time = time.perf_counter()

    avg_latency_ms = ((end_time - start_time) / len(test_samples)) * 1000.0
    return avg_latency_ms


def main():
    parser = argparse.ArgumentParser(description="Run retrosynthesis reranking experiments")
    parser.add_argument("--jsonl", type=str, required=True, help="Path to rerank_dataset.jsonl")
    parser.add_argument("--cache", type=str, required=True, help="Path to embedding cache .pkl")
    parser.add_argument("--seeds", type=str, default="42,43,44", help="Comma-separated seeds to run")
    parser.add_argument("--split_seed", type=int, default=123, help="Fixed seed for dataset splits")
    parser.add_argument(
        "--feature_mode",
        type=str,
        default="3d+prior",
        choices=["prior_only", "2d", "3d", "2d+prior", "3d+prior"],
        help="Feature abstraction set to use",
    )
    parser.add_argument(
        "--negative_mining",
        type=str,
        default="random",
        choices=["random", "mixed"],
        help="Negative mining strategy",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--hidden_dims", type=str, default="32,16", help="Hidden layers of the MLP scorer")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout rate")
    parser.add_argument("--weight_decay", type=float, default=1e-3, help="Weight decay for regularization")
    parser.add_argument("--margin", type=float, default=0.1, help="Margin for pairwise ranking loss")
    parser.add_argument("--max_neg_per_pos", type=int, default=5, help="Maximum negatives to pair with each positive")
    parser.add_argument("--device", type=str, default="cpu", help="Device to train on (GPU disabled: Quadro P4000 CC 6.1 is incompatible with this PyTorch build)")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Directory to save experiment results")
    parser.add_argument("--limit", type=int, default=None, help="Limit input products for fast testing")
    parser.add_argument("--dataset_cache_dir", type=str, default="outputs/dataset_cache",
                        help="Directory to cache built datasets (avoids re-building pairs on reruns)")
    parser.add_argument("--no_cache", action="store_true",
                        help="Force rebuild dataset even if cache exists")
    args = parser.parse_args()

    # Parse inputs
    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    hidden_dims = [int(h.strip()) for h in args.hidden_dims.split(",") if h.strip()]

    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().isoformat()

    logger.info("=" * 80)
    logger.info("STARTING RETROSYNTHESIS RERANKING EXPERIMENTS")
    logger.info(f"Feature Mode    : {args.feature_mode}")
    logger.info(f"Negative Mining : {args.negative_mining}")
    logger.info(f"Split Seed      : {args.split_seed}")
    logger.info(f"Training Seeds  : {seeds}")
    logger.info(f"Device          : {args.device}")
    logger.info("=" * 80)

    results_by_seed = {}
    latencies = []

    # Encoder is only needed when dataset cache is missing.
    # Lazily initialise so machines without atom_embeddings.pkl can still
    # run training + eval from cache.
    _encoder_cache = {}

    def _get_encoder():
        if "enc" not in _encoder_cache:
            logger.info("Initialising CachedUniMolEncoder from %s ...", args.cache)
            _encoder_cache["enc"] = CachedUniMolEncoder(
                args.cache, fallback_device=args.device, log_misses=False
            )
        return _encoder_cache["enc"]

    for seed in seeds:
        logger.info(f"\n--- Running Seed {seed} ---")

        # Step 1: resolve dataset (cache hit or build from scratch)
        os.makedirs(args.dataset_cache_dir, exist_ok=True)
        cache_key = (
            f"{args.feature_mode}_split{args.split_seed}_seed{seed}"
            f"_{args.negative_mining}_maxneg{args.max_neg_per_pos}"
        )
        cache_file = os.path.join(args.dataset_cache_dir, f"dataset_{cache_key}.pkl")

        eval_feat_matrices = None   # pre-computed eval features; None = recompute later

        if not args.no_cache and os.path.exists(cache_file):
            logger.info("Loading cached dataset from %s ...", cache_file)
            with open(cache_file, "rb") as f:
                cached = pickle.load(f)
            # Support both old 3-tuple and new 4-tuple cache format
            if len(cached) == 4:
                train_ds, eval_pwc, eval_gt, eval_feat_matrices = cached
            else:
                train_ds, eval_pwc, eval_gt = cached
            logger.info(
                "Cache hit: %d train pairs, %d eval products (eval features: %s).",
                len(train_ds), len(eval_pwc),
                "cached" if eval_feat_matrices is not None else "will recompute",
            )

        # Step 2: init extractor (dummy encoder OK when eval features cached)
        if eval_feat_matrices is not None:
            # Encoder not needed — all features pre-computed in cache.
            # Use a lightweight dummy encoder so FeatureExtractor can initialise.
            import pathlib
            _dummy_cache = pathlib.Path(args.dataset_cache_dir) / "_dummy_encoder_cache.pkl"
            if not _dummy_cache.exists():
                _dummy_cache.write_bytes(pickle.dumps({}))
            from rerank.cached_encoder import CachedUniMolEncoder as _DummyEnc
            extractor = FeatureExtractor(
                _DummyEnc(str(_dummy_cache), fallback_device="cpu", log_misses=False),
                feature_mode=args.feature_mode,
            )
        else:
            # Cache miss — need real encoder to build pairs + eval features
            extractor = FeatureExtractor(_get_encoder(), feature_mode=args.feature_mode)
            train_ds, eval_pwc, eval_gt = build_train_eval_datasets(
                jsonl_path=args.jsonl,
                feature_extractor=extractor,
                train_ratio=0.8,
                max_neg_per_pos=args.max_neg_per_pos,
                split_seed=args.split_seed,
                train_seed=seed,
                negative_mining=args.negative_mining,
            )
            # Pre-compute eval feature matrices (raw, unnormalised) so that
            # subsequent runs on machines without atom_embeddings.pkl work.
            logger.info("Pre-computing eval feature matrices for %d products ...", len(eval_pwc))
            eval_feat_matrices = []
            for prod_smi, candidates in eval_pwc:
                sorted_cands = sorted(candidates, key=lambda c: float(c["prior"]), reverse=True)
                feat_mat = extractor.extract_features_batch(
                    product_smiles=prod_smi,
                    candidates=[str(c["smiles"]) for c in sorted_cands],
                    log_probs=[float(c["prior"]) for c in sorted_cands],
                    ranks=list(range(len(sorted_cands))),
                )
                eval_feat_matrices.append(feat_mat)
            logger.info("Saving dataset cache (4-tuple) to %s ...", cache_file)
            with open(cache_file, "wb") as f:
                pickle.dump((train_ds, eval_pwc, eval_gt, eval_feat_matrices), f, protocol=4)
            logger.info("Dataset cache saved.")

        if args.limit:
            # For quick testing, limit eval size
            eval_pwc = eval_pwc[:args.limit]
            eval_gt = eval_gt[:args.limit]

        # Fit normalizer on training split
        norm_path = os.path.join(args.output_dir, f"normalizer_seed{seed}.npz")
        normalizer = fit_normalizer_from_dataset(train_ds)
        normalizer.save(norm_path)

        # Apply normalizer to dataset and extractor
        train_ds.apply_normalizer(normalizer)
        extractor.normalizer = normalizer

        # Initialize RankerMLP model matching feature dimension
        model = RankerMLP(
            input_dim=extractor.feature_dim,
            hidden_dims=hidden_dims,
            dropout=args.dropout,
            use_batch_norm=False,  # FeatureNormalizer already standardizes inputs;
                                   # BatchNorm caused train(CUDA)/eval(CPU) mismatch → score inversion
        )

        # Train config
        ckpt_path = os.path.join(args.output_dir, f"ranker_seed{seed}_best.pt")
        config = TrainerConfig(
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            margin=args.margin,
            n_epochs=args.epochs,
            batch_size=args.batch_size,
            device=args.device,
            seed=seed,
            checkpoint_path=ckpt_path,
            # Disable pair-level val split: leakage makes val loss unreliable
            # for early stopping. Linear model won't overfit; train full epochs.
            val_fraction=0.0,
        )

        trainer = RankerTrainer(model=model, config=config)
        trainer.fit(train_ds)

        # Load best model for evaluation
        eval_device = torch.device("cpu")
        model.load_state_dict(torch.load(ckpt_path, map_location=eval_device))
        model.to(eval_device).eval()
        
        # Create Reranker (needed for latency benchmark + eval)
        # If eval feature matrices are cached, use fast direct scoring instead
        # of going through the full encoder pipeline.
        reranker = Reranker(feature_extractor=extractor, model=model, name=f"Reranker-Seed{seed}")

        def _rerank_with_precomputed(
            pwc, feat_matrices, norm, mdl
        ):
            """Score eval products using pre-computed (unnormalised) features."""
            results = []
            for (prod, cands), raw_feat in zip(pwc, feat_matrices):
                sorted_cands = sorted(cands, key=lambda c: float(c["prior"]), reverse=True)
                feat_norm = norm.transform(raw_feat.astype(np.float32))
                scores = mdl.score_numpy(feat_norm)
                order = np.argsort(scores)[::-1]
                results.append(([sorted_cands[i] for i in order], scores[order]))
            return results

        # Latency Benchmark (always uses reranker pipeline for realistic timing)
        latency_ms = benchmark_latency(reranker, eval_pwc)
        latencies.append(latency_ms)
        logger.info(f"Average Inference Latency for seed {seed}: {latency_ms:.2f} ms/product")

        # Evaluate reranking performance
        # If eval features are cached, bypass the encoder entirely for evaluation.
        eval_csv = os.path.join(args.output_dir, f"eval_seed{seed}.csv")
        if eval_feat_matrices is not None:
            precomputed = _rerank_with_precomputed(eval_pwc, eval_feat_matrices, normalizer, model)
        else:
            precomputed = None

        eval_res = evaluate_reranking(
            products_with_candidates=eval_pwc,
            ground_truths=eval_gt,
            reranker=reranker,
            ks=[1, 3, 5, 10],
            output_csv=eval_csv,
            precomputed_reranked_results=precomputed,
        )


        results_by_seed[seed] = {
            "top1": eval_res.reranked_accuracy[1],
            "top3": eval_res.reranked_accuracy[3],
            "top5": eval_res.reranked_accuracy[5],
            "top10": eval_res.reranked_accuracy[10],
            "mrr": eval_res.reranked_mrr,
            "baseline_top1": eval_res.baseline_accuracy[1],
            "baseline_top3": eval_res.baseline_accuracy[3],
            "baseline_top5": eval_res.baseline_accuracy[5],
            "baseline_top10": eval_res.baseline_accuracy[10],
            "baseline_mrr": eval_res.baseline_mrr,
        }

    # Aggregate results
    metrics = ["top1", "top3", "top5", "top10", "mrr"]
    aggregated = {}
    for m in metrics:
        vals = [results_by_seed[s][m] for s in seeds]
        aggregated[f"{m}_mean"] = float(np.mean(vals))
        aggregated[f"{m}_std"] = float(np.std(vals))

    # Baseline scores (from first seed as baseline is deterministic under same split_seed)
    ref_seed = seeds[0]
    for m in metrics:
        aggregated[f"baseline_{m}"] = float(results_by_seed[ref_seed][f"baseline_{m}"])

    avg_latency = float(np.mean(latencies))
    std_latency = float(np.std(latencies))

    logger.info("\n" + "=" * 80)
    logger.info("AGGREGATED RESULTS")
    logger.info(f"Latency: {avg_latency:.2f} ± {std_latency:.2f} ms/product")
    logger.info("-" * 80)
    logger.info(f"Metric   | {'Baseline':<12} | {'Reranked (Mean ± Std)':<22}")
    logger.info("-" * 80)
    for m in metrics:
        b_val = aggregated[f"baseline_{m}"]
        r_mean = aggregated[f"{m}_mean"]
        r_std = aggregated[f"{m}_std"]
        logger.info(f"{m.upper():<8} | {b_val:<12.4f} | {r_mean:.4f} ± {r_std:.4f}")
    logger.info("=" * 80)

    # Save outputs
    # 1. Feature Stats & Diagnostics info
    # We sample feature diagnostics from the last run's normalizer
    feature_stats = {
        "feature_names": extractor.normalizer.mean_.tolist(),  # placeholder keys
        "mean": normalizer.mean_.tolist(),
        "std": normalizer.std_.tolist(),
    }
    with open(os.path.join(args.output_dir, "feature_stats.json"), "w") as f:
        json.dump(feature_stats, f, indent=2)

    # 2. Latency JSON
    latency_dict = {
        "individual_latencies_ms": latencies,
        "mean_latency_ms": avg_latency,
        "std_latency_ms": std_latency,
    }
    with open(os.path.join(args.output_dir, "latency.json"), "w") as f:
        json.dump(latency_dict, f, indent=2)

    # 3. Per seed metrics
    with open(os.path.join(args.output_dir, "per_seed_metrics.json"), "w") as f:
        json.dump(results_by_seed, f, indent=2)

    # 4. Summary CSV
    summary_data = {
        "timestamp": timestamp,
        "feature_mode": args.feature_mode,
        "negative_mining": args.negative_mining,
        "split_seed": args.split_seed,
        "seeds": str(seeds),
        "mean_latency_ms": avg_latency,
        **aggregated
    }
    summary_df = pd.DataFrame([summary_data])
    summary_csv_path = os.path.join(args.output_dir, "experiment_summary.csv")
    
    # Append if exists, otherwise write header
    if os.path.exists(summary_csv_path):
        summary_df.to_csv(summary_csv_path, mode="a", header=False, index=False)
    else:
        summary_df.to_csv(summary_csv_path, index=False)
    logger.info(f"Saved aggregated summary to {summary_csv_path}")

    # 5. Manifest JSON
    manifest = {
        "timestamp": timestamp,
        "git_commit": get_git_commit(),
        "args": vars(args),
        "aggregated_metrics": aggregated,
        "latency_metrics": latency_dict,
        "encoder_coverage": _encoder_cache["enc"].get_coverage_metrics() if "enc" in _encoder_cache and hasattr(_encoder_cache["enc"], "get_coverage_metrics") else None
    }
    manifest_path = os.path.join(args.output_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info(f"Saved experiment manifest metadata to {manifest_path}")


if __name__ == "__main__":
    main()
