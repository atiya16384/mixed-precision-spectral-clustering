"""
Benchmark runner: sweeps the full experimental matrix and saves results as CSV.
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

from baseline import spectral_cluster, build_similarity_graph, build_laplacian
from evaluate import evaluate


def run_matrix(data_dir: str, output_csv: str, max_n: int = 100000):
    """Run the full experimental matrix across all datasets."""
    datasets = sorted(glob.glob(os.path.join(data_dir, "*_X.npy")))
    if not datasets:
        print(f"No datasets found in {data_dir}. Run generate_data.py first.")
        sys.exit(1)

    precision_modes = ["fp64", "fp32", "fp16"]
    refinement_configs = {
        "fp64": [0],
        "fp32": [0, 1, 2, 5],
        "fp16": [0, 1, 2, 5],
    }

    all_results = []
    total_runs = 0

    for data_path in datasets:
        X = np.load(data_path)
        n, d = X.shape
        if n > max_n:
            print(f"Skipping {os.path.basename(data_path)} (n={n} > max_n={max_n})")
            continue

        label_path = data_path.replace("_X.npy", "_y.npy")
        y_true = np.load(label_path)
        k = len(np.unique(y_true))
        dataset_name = os.path.basename(data_path).replace("_X.npy", "")

        print(f"\n{'='*60}")
        print(f"Dataset: {dataset_name} (n={n}, d={d}, k={k})")
        print(f"{'='*60}")

        # build graph once for residual computation
        W = build_similarity_graph(X)
        L = build_laplacian(W)

        # FP64 reference
        ref_result = spectral_cluster(X, k, "fp64", 0)

        for prec in precision_modes:
            for steps in refinement_configs[prec]:
                total_runs += 1
                print(f"  [{total_runs}] {prec}, refine={steps}...", end=" ", flush=True)

                try:
                    result = spectral_cluster(X, k, prec, steps)
                    metrics = evaluate(
                        result, y_true, L, ref_result,
                        fp64_time=ref_result.time_total,
                    )

                    row = {
                        "dataset": dataset_name,
                        "n_samples": n,
                        "n_features": d,
                        "n_clusters": k,
                        "precision": prec,
                        "refinement_steps": steps,
                        "nmi": metrics.nmi,
                        "ari": metrics.ari,
                        "eigenvalue_residual": metrics.eigenvalue_residual,
                        "eigenvector_angular_error": metrics.eigenvector_angular_error,
                        "time_total": metrics.time_total,
                        "time_graph": metrics.time_graph,
                        "time_eigen": metrics.time_eigen,
                        "time_kmeans": metrics.time_kmeans,
                        "time_refinement": metrics.time_refinement,
                        "refinement_cost_ratio": metrics.refinement_cost_ratio,
                        "speedup_vs_fp64": ref_result.time_total / max(result.time_total, 1e-10),
                    }
                    all_results.append(row)
                    print(f"NMI={metrics.nmi:.3f}, ARI={metrics.ari:.3f}, "
                          f"t={metrics.time_total:.3f}s")

                except Exception as e:
                    print(f"FAILED: {e}")
                    all_results.append({
                        "dataset": dataset_name,
                        "n_samples": n,
                        "n_features": d,
                        "n_clusters": k,
                        "precision": prec,
                        "refinement_steps": steps,
                        "error": str(e),
                    })

    df = pd.DataFrame(all_results)
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"\n{'='*60}")
    print(f"Results saved to {output_csv}")
    print(f"Total runs: {total_runs}")
    print(f"Successful: {len(df[df.get('error').isna() if 'error' in df.columns else True])}")


def main():
    parser = argparse.ArgumentParser(description="Run full benchmark matrix")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default="results/cpu_baseline.csv")
    parser.add_argument("--max-n", type=int, default=100000,
                        help="Skip datasets larger than this")
    args = parser.parse_args()
    run_matrix(args.data_dir, args.output, args.max_n)


if __name__ == "__main__":
    main()
