"""
Generate synthetic datasets for spectral clustering benchmarks.
Saves to data/ with ground-truth labels for quality evaluation.
"""

import argparse
import os
import numpy as np
from sklearn.datasets import make_blobs, make_moons, make_circles


def generate_blobs(n_samples, n_features, n_clusters, cluster_std=1.0, random_state=42):
    """Generate isotropic Gaussian blobs with controlled separation."""
    X, y = make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=n_clusters,
        cluster_std=cluster_std,
        random_state=random_state,
    )
    return X, y


def generate_moons(n_samples, noise=0.05, random_state=42):
    """Generate two interleaving half-moons (2D, 2 clusters).
    Spectral clustering handles this well; K-means does not."""
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    return X, y


def generate_circles(n_samples, noise=0.05, factor=0.5, random_state=42):
    """Generate concentric circles (2D, 2 clusters).
    Another case where spectral clustering outperforms K-means."""
    X, y = make_circles(
        n_samples=n_samples, noise=noise, factor=factor, random_state=random_state
    )
    return X, y


def generate_high_dim_blobs(n_samples, n_features, n_clusters, random_state=42):
    """Generate blobs in high-dimensional space with some noisy dimensions."""
    X, y = make_blobs(
        n_samples=n_samples,
        n_features=n_clusters * 2,  # informative dimensions
        centers=n_clusters,
        cluster_std=1.0,
        random_state=random_state,
    )
    # pad with noise dimensions
    noise_dims = n_features - X.shape[1]
    if noise_dims > 0:
        noise = np.random.RandomState(random_state).randn(n_samples, noise_dims) * 0.5
        X = np.hstack([X, noise])
    return X, y


def save_dataset(X, y, name, output_dir="data"):
    """Save dataset and labels as .npy files."""
    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, f"{name}_X.npy"), X)
    np.save(os.path.join(output_dir, f"{name}_y.npy"), y)
    print(f"Saved {name}: X={X.shape}, k={len(np.unique(y))}")


def main():
    parser = argparse.ArgumentParser(description="Generate benchmark datasets")
    parser.add_argument("--output-dir", default="data", help="Output directory")
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[1000, 10000, 100000],
        help="Sample sizes to generate",
    )
    args = parser.parse_args()

    for n in args.sizes:
        # Standard blobs — varying k and d
        for k in [5, 10, 50]:
            for d in [10, 50, 100]:
                if k > n // 10:
                    continue  # skip nonsensical combinations
                name = f"blobs_n{n}_k{k}_d{d}"
                X, y = generate_blobs(n, d, k)
                save_dataset(X, y, name, args.output_dir)

        # High-dimensional with noise
        for k in [5, 10]:
            name = f"highdim_n{n}_k{k}_d100"
            X, y = generate_high_dim_blobs(n, 100, k)
            save_dataset(X, y, name, args.output_dir)

        # Non-convex shapes (2D only, useful for qualitative evaluation)
        if n <= 50000:
            X, y = generate_moons(n)
            save_dataset(X, y, f"moons_n{n}", args.output_dir)

            X, y = generate_circles(n)
            save_dataset(X, y, f"circles_n{n}", args.output_dir)

    print(f"\nAll datasets saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
