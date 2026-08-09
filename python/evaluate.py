"""
Evaluation metrics for spectral clustering quality and numerical accuracy.
Used by both the Python baseline and as post-processing for C++/CUDA outputs.
"""

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score


@dataclass
class ClusteringResult:
    """Container for a single clustering run's results."""

    labels: np.ndarray
    eigenvalues: Optional[np.ndarray] = None
    eigenvectors: Optional[np.ndarray] = None
    time_total: float = 0.0
    time_graph: float = 0.0
    time_eigen: float = 0.0
    time_kmeans: float = 0.0
    time_refinement: float = 0.0
    gpu_memory_mb: float = 0.0
    precision_mode: str = "fp64"
    refinement_steps: int = 0
    n_samples: int = 0
    n_clusters: int = 0
    n_features: int = 0
    laplacian_type: str = "dense"


@dataclass
class QualityMetrics:
    """All quality and performance metrics for a single run."""

    nmi: float = 0.0
    ari: float = 0.0
    eigenvalue_residual: float = 0.0
    eigenvector_angular_error: float = 0.0
    time_total: float = 0.0
    time_graph: float = 0.0
    time_eigen: float = 0.0
    time_kmeans: float = 0.0
    time_refinement: float = 0.0
    refinement_cost_ratio: float = 0.0
    gpu_memory_mb: float = 0.0
    precision_mode: str = "fp64"
    refinement_steps: int = 0
    n_samples: int = 0
    n_clusters: int = 0
    n_features: int = 0
    laplacian_type: str = "dense"


def compute_nmi(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Normalised Mutual Information between true and predicted labels."""
    return normalized_mutual_info_score(labels_true, labels_pred)


def compute_ari(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Adjusted Rand Index between true and predicted labels."""
    return adjusted_rand_score(labels_true, labels_pred)


def compute_eigenvalue_residual(
    L: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
) -> float:
    """
    Relative residual: ||L @ V - V @ diag(λ)|| / ||L||
    Measures how accurately the eigendecomposition was computed.
    """
    k = len(eigenvalues)
    V = eigenvectors[:, :k]
    LV = L @ V
    VD = V * eigenvalues[np.newaxis, :]
    residual = np.linalg.norm(LV - VD, "fro")
    L_norm = np.linalg.norm(L, "fro")
    if L_norm < 1e-15:
        return 0.0
    return residual / L_norm


def compute_eigenvector_angular_error(
    V_ref: np.ndarray, V_test: np.ndarray
) -> float:
    """
    Mean angular error between reference and test eigenvectors.
    Accounts for sign ambiguity by taking min(angle, pi - angle).
    """
    k = min(V_ref.shape[1], V_test.shape[1])
    angles = []
    for i in range(k):
        v_ref = V_ref[:, i]
        v_test = V_test[:, i]
        # normalise
        v_ref = v_ref / (np.linalg.norm(v_ref) + 1e-15)
        v_test = v_test / (np.linalg.norm(v_test) + 1e-15)
        # cosine similarity, handle sign ambiguity
        cos_sim = np.clip(np.abs(np.dot(v_ref, v_test)), 0.0, 1.0)
        angle = np.arccos(cos_sim)
        angles.append(angle)
    return float(np.mean(angles))


def compute_refinement_cost_ratio(time_refinement: float, time_saved: float) -> float:
    """
    Ratio of time spent in refinement to time saved by using reduced precision.
    < 1.0 means refinement is worth it; > 1.0 means you should just use higher precision.
    """
    if time_saved <= 0:
        return float("inf")
    return time_refinement / time_saved


def evaluate(
    result: ClusteringResult,
    labels_true: np.ndarray,
    L: Optional[np.ndarray] = None,
    ref_result: Optional[ClusteringResult] = None,
    fp64_time: float = 0.0,
) -> QualityMetrics:
    """
    Compute all quality metrics for a clustering result.

    Args:
        result: The clustering result to evaluate
        labels_true: Ground-truth labels
        L: The graph Laplacian (for eigenvalue residual)
        ref_result: FP64 reference result (for eigenvector angular error)
        fp64_time: FP64 baseline time (for refinement cost ratio)
    """
    metrics = QualityMetrics(
        nmi=compute_nmi(labels_true, result.labels),
        ari=compute_ari(labels_true, result.labels),
        time_total=result.time_total,
        time_graph=result.time_graph,
        time_eigen=result.time_eigen,
        time_kmeans=result.time_kmeans,
        time_refinement=result.time_refinement,
        gpu_memory_mb=result.gpu_memory_mb,
        precision_mode=result.precision_mode,
        refinement_steps=result.refinement_steps,
        n_samples=result.n_samples,
        n_clusters=result.n_clusters,
        n_features=result.n_features,
        laplacian_type=result.laplacian_type,
    )

    # Eigenvalue residual
    if L is not None and result.eigenvalues is not None and result.eigenvectors is not None:
        metrics.eigenvalue_residual = compute_eigenvalue_residual(
            L, result.eigenvalues, result.eigenvectors
        )

    # Eigenvector angular error vs FP64 reference
    if ref_result is not None and ref_result.eigenvectors is not None and result.eigenvectors is not None:
        metrics.eigenvector_angular_error = compute_eigenvector_angular_error(
            ref_result.eigenvectors, result.eigenvectors
        )

    # Refinement cost ratio
    if fp64_time > 0 and result.time_refinement > 0:
        time_saved = fp64_time - (result.time_total - result.time_refinement)
        metrics.refinement_cost_ratio = compute_refinement_cost_ratio(
            result.time_refinement, time_saved
        )

    return metrics


class Timer:
    """Context manager for timing code blocks."""

    def __init__(self):
        self.elapsed = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self._start
