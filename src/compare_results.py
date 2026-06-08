import json
import os
import numpy as np

def load_metrics(path):
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)

def main():
    exp_2d_path = "outputs/exp_2d/per_seed_metrics.json"
    exp_3d_path = "outputs/exp_3d/per_seed_metrics.json"
    
    metrics_2d = load_metrics(exp_2d_path)
    metrics_3d = load_metrics(exp_3d_path)
    
    if metrics_2d is None:
        print(f"Error: 2D metrics file not found at {exp_2d_path}")
        print("Please make sure you have run the 2D experiment first.")
        return
        
    if metrics_3d is None:
        print(f"Error: 3D metrics file not found at {exp_3d_path}")
        print("Please make sure you have run the 3D experiment first.")
        return

    # Metrics keys
    keys = ["top1", "top3", "top5", "top10", "mrr"]
    
    print("\n" + "="*80)
    print("               2D vs 3D RETROSYNTHESIS RERANKING COMPARISON")
    print("="*80)
    print(f"{'Metric':<10} | {'Baseline':<12} | {'2D+Prior Model':<18} | {'3D+Prior Model (UniMol)':<24} | {'Delta (3D - 2D)':<15}")
    print("-"*80)
    
    for k in keys:
        # Baseline is the same across seeds
        first_seed_2d = list(metrics_2d.keys())[0]
        baseline = metrics_2d[first_seed_2d][f"baseline_{k}"]
        
        vals_2d = [metrics_2d[s][k] for s in metrics_2d]
        vals_3d = [metrics_3d[s][k] for s in metrics_3d]
        
        mean_2d, std_2d = np.mean(vals_2d), np.std(vals_2d)
        mean_3d, std_3d = np.mean(vals_3d), np.std(vals_3d)
        
        delta = mean_3d - mean_2d
        sign = "+" if delta >= 0 else ""
        
        print(f"{k.upper():<10} | {baseline:<12.4f} | {mean_2d:.4f} \u00b1 {std_2d:.4f}  | {mean_3d:.4f} \u00b1 {std_3d:.4f}      | {sign}{delta:.4f}")
        
    print("="*80)
    
    # Read latency
    def load_latency(path):
        if os.path.exists(path):
            with open(path, "r") as f:
                return json.load(f).get("mean_latency_ms", 0.0)
        return 0.0
        
    lat_2d = load_latency("outputs/exp_2d/latency.json")
    lat_3d = load_latency("outputs/exp_3d/latency.json")
    if lat_2d > 0 and lat_3d > 0:
        print(f"Latency 2D: {lat_2d:.2f} ms/product | Latency 3D (UniMol): {lat_3d:.2f} ms/product")
        print("="*80)

if __name__ == "__main__":
    main()
