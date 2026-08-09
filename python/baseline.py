"""
CPU baseline: spectral clustering with per-phase timing and simulated precision modes.

This serves as:
1. The reference implementation to benchmark GPU results against
2. A demonstration that reduced precision degrades quality (motivating iterative refinement)
3. The evaluation pipeline that C++/CUDA results feed into
"""

import argparse
import os
import time

import numpy as np
from scipy.sparse.csgraph import laplacian as compute_laplacian
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import rbf_kernel

from evaluate import ClusteringResult, QualityMetrics, Timer, evaluate


def build_similarity_graph(X: np.ndarray, gamma: float = None) -> np.ndarray:
    """Build the Gaussian similarity matrix W = exp(-gamma * ||x_i - x_j||^2)."""
    if gamma is None:
        # default: 1 / n_features (sklearn convention)
        gamma = 1.0 / X.shape[1]
    W = rbf_kernel(X, gamma=gamma)
    return W


def build_laplacian(W: np.ndarray, normalised: bool = True) -> np.ndarray:
    """Build the graph Laplacian from the similarity matrix.

    normalised=True gives the symmetric normalised Laplacian:
        L_sym = D^{-1/2} L D^{-1/2} = I - D^{-1/2} W D^{-1/2}
    which is what spectral clustering actually uses.
    """
    L = compute_laplacian(W, normed=normalised)
    return L


def eigen_decompose(L: np.ndarray, k: int, dtype=np.float64):
    """Compute k smallest eigenvectors of L at a given precision.

    Args:
        L: Laplacian matrix
        k: number of eigenvectors
        dtype: np.float64, np.float32, or np.float16 to simulate precision
    """
    # cast to target precision
    L_cast = L.astype(dtype)

    # float16 is not supported by scipy eigh, so upcast for the solve
    # but the INPUT is at reduced precision — this simulates the effect
    # of reduced-precision representation on the eigendecomposition
    if dtype == np.float16:
        L_solve = L_cast.astype(np.float32)
    else:
        L_solve = L_cast

    eigenvalues, eigenvectors = eigh(
        L_solve, subset_by_index=[0, k - 1]
    )

    return eigenvalues.astype(np.float64), eigenvectors.astype(np.float64)


def iterative_refinement(
    L: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    n_steps: int = 1,
    working_precision=np.float64,
) -> tuple:
    """
    Iterative refinement of eigenvectors.

    Given approximate eigenpairs (λ_i, v_i), refine by solving
    the correction equation in higher precision.

    This is a simplified version — production implementations
    use more sophisticated approaches (e.g., inverse iteration
    or Rayleigh quotient iteration).
    """
    k = len(eigenvalues)
    V = eigenvectors[:, :k].copy()
    lam = eigenvalues[:k].copy()
    L_hp = L.astype(working_precision)
    n = L.shape[0]

    for step in range(n_steps):
        for i in range(k):
            v = V[:, i].astype(working_precision)

            # compute residual r = L @ v - lambda * v in high precision
            r = L_hp @ v - lam[i] * v

            # solve correction: (L - lambda*I) @ delta = -r
            # use shifted system — add a small regularisation for stability
            shift = lam[i]
            A = L_hp - shift * np.eye(n, dtype=working_precision)
            A += 1e-10 * np.eye(n, dtype=working_precision)

            try:
                delta = np.linalg.solve(A, -r)
            except np.linalg.LinAlgError:
                continue

            # update
            v_new = v + delta
            v_new = v_new / np.linalg.norm(v_new)
            V[:, i] = v_new.astype(np.float64)

            # update eigenvalue via Rayleigh quotient
            lam[i] = float(v_new @ L_hp @ v_new)

    return lam, V


def spectral_cluster(
    X: np.ndarray,
    k: int,
    precision: str = "fp64",
    refinement_steps: int = 0,
    gamma: float = None,
) -> ClusteringResult:
    """
    Full spectral clustering pipeline with per-phase timing.

    Args:
        X: input data (n_samples, n_features)
        k: number of clusters
        precision: 'fp64', 'fp32', or 'fp16'
        refinement_steps: number of iterative refinement steps (0 = none)
        gamma: RBF kernel parameter (None = auto)
    """
    n, d = X.shape
    dtype_map = {"fp64": np.float64, "fp32": np.float32, "fp16": np.float16}
    dtype = dtype_map[precision]

    # Phase 1: Graph construction
    with Timer() as t_graph:
        W = build_similarity_graph(X, gamma)
        L = build_laplacian(W, normalised=True)
    
    # Phase 2: Eigendecomposition
    with Timer() as t_eigen:
        eigenvalues, eigenvectors = eigen_decompose(L, k, dtype)

    # Phase 3: Iterative refinement (optional)
    with Timer() as t_refine:
        if refinement_steps > 0:
            eigenvalues, eigenvectors = iterative_refinement(
                L, eigenvalues, eigenvectors, refinement_steps
            )

    # Phase 4: K-means on spectral embedding
    with Timer() as t_kmeans:
        # normalise rows of eigenvector matrix
        V = eigenvectors[:, :k]
        norms = np.linalg.norm(V, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-10)
        V_norm = V / norms

        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(V_norm)

    total_time = t_graph.elapsed + t_eigen.elapsed + t_refine.elapsed + t_kmeans.elapsed

    return ClusteringResult(
        labels=labels,
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        time_total=total_time,
        time_graph=t_graph.elapsed,
        time_eigen=t_eigen.elapsed,
        time_kmeans=t_kmeans.elapsed,
        time_refinement=t_refine.elapsed,
        precision_mode=precision,
        refinement_steps=refinement_steps,
        n_samples=n,
        n_clusters=k,
        n_features=d,
        laplacian_type="dense",
    )


def run_single(data_path: str, k: int, precision: str, refinement_steps: int):
    """Run a single benchmark and print results."""
    X = np.load(data_path)
    label_path = data_path.replace("_X.npy", "_y.npy")
    y_true = np.load(label_path)

    print(f"\n{'='*70}")
    print(f"Dataset: {os.path.basename(data_path)}")
    print(f"n={X.shape[0]}, d={X.shape[1]}, k={k}")
    print(f"Precision: {precision}, Refinement steps: {refinement_steps}")
    print(f"{'='*70}")

    result = spectral_cluster(X, k, precision, refinement_steps)

    # get Laplacian for residual computation
    W = build_similarity_graph(X)
    L = build_laplacian(W)

    # FP64 reference for eigenvector comparison
    ref_result = None
    if precision != "fp64":
        ref_result = spectral_cluster(X, k, "fp64", 0)

    metrics = evaluate(
        result, y_true, L, ref_result,
        fp64_time=ref_result.time_total if ref_result else result.time_total,
    )

    print(f"\nQuality:")
    print(f"  NMI:                    {metrics.nmi:.4f}")
    print(f"  ARI:                    {metrics.ari:.4f}")
    print(f"  Eigenvalue residual:    {metrics.eigenvalue_residual:.2e}")
    if ref_result:
        print(f"  Eigenvec angular error: {metrics.eigenvector_angular_error:.4f} rad")
    print(f"\nTiming:")
    print(f"  Graph construction:     {metrics.time_graph:.4f}s")
    print(f"  Eigendecomposition:     {metrics.time_eigen:.4f}s")
    print(f"  Refinement:             {metrics.time_refinement:.4f}s")
    print(f"  K-means:                {metrics.time_kmeans:.4f}s")
    print(f"  Total:                  {metrics.time_total:.4f}s")
    if ref_result:
        speedup = ref_result.time_total / max(result.time_total, 1e-10)
        print(f"  Speedup vs FP64:        {speedup:.2f}x")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Spectral clustering CPU baseline")
    parser.add_argument("--data", default="data/blobs_n1000_k5_d10_X.npy")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--precision", choices=["fp64", "fp32", "fp16"], default="fp64")
    parser.add_argument("--refinement-steps", type=int, default=0)
    parser.add_argument(
        "--sweep", action="store_true",
        help="Run all precision modes with 0,1,2,5 refinement steps",
    )
    args = parser.parse_args()

    if args.sweep:
        for prec in ["fp64", "fp32", "fp16"]:
            steps_list = [0] if prec == "fp64" else [0, 1, 2, 5]
            for steps in steps_list:
                run_single(args.data, args.k, prec, steps)
    else:
        run_single(args.data, args.k, args.precision, args.refinement_steps)


if __name__ == "__main__":
    main()
