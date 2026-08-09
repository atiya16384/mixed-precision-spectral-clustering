/**
 * CPU-only spectral clustering using Eigen for eigendecomposition.
 * Used as a reference when no GPU is available, and for validation.
 */

#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <iostream>
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include "spectral.h"
#include "graph.h"
#include "kmeans.h"

namespace spectral {

// ============================================================
// CPU graph construction
// ============================================================

void build_similarity_cpu(const double* X, int n, int d, double gamma, double* W) {
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            double dist_sq = 0.0;
            for (int f = 0; f < d; ++f) {
                double diff = X[i * d + f] - X[j * d + f];
                dist_sq += diff * diff;
            }
            double w = std::exp(-gamma * dist_sq);
            W[i * n + j] = w;
            W[j * n + i] = w;
        }
    }
}

void build_laplacian_cpu(const double* W, int n, double* L) {
    // degree vector
    std::vector<double> D(n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            D[i] += W[i * n + j];
        }
    }

    // L_sym = I - D^{-1/2} W D^{-1/2}
    for (int i = 0; i < n; ++i) {
        double di = (D[i] > 1e-15) ? 1.0 / std::sqrt(D[i]) : 0.0;
        for (int j = 0; j < n; ++j) {
            double dj = (D[j] > 1e-15) ? 1.0 / std::sqrt(D[j]) : 0.0;
            L[i * n + j] = -di * W[i * n + j] * dj;
            if (i == j) L[i * n + j] += 1.0;
        }
    }
}

// ============================================================
// CPU K-means (Lloyd's algorithm)
// ============================================================

void kmeans_cpu(const double* V, int n, int k, int d, int max_iter, int* labels) {
    // V is column-major (d columns each of length n)
    // initialise centroids from first k points
    std::vector<double> centroids(k * d);
    for (int c = 0; c < k; ++c) {
        for (int f = 0; f < d; ++f) {
            centroids[c * d + f] = V[f * n + c];  // col-major access
        }
    }

    std::vector<int> counts(k);

    for (int iter = 0; iter < max_iter; ++iter) {
        bool changed = false;

        // assign
        for (int i = 0; i < n; ++i) {
            double best_dist = 1e30;
            int best = 0;
            for (int c = 0; c < k; ++c) {
                double dist = 0.0;
                for (int f = 0; f < d; ++f) {
                    double diff = V[f * n + i] - centroids[c * d + f];
                    dist += diff * diff;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best = c;
                }
            }
            if (labels[i] != best) changed = true;
            labels[i] = best;
        }

        if (!changed) break;

        // update centroids
        std::fill(centroids.begin(), centroids.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);
        for (int i = 0; i < n; ++i) {
            int c = labels[i];
            counts[c]++;
            for (int f = 0; f < d; ++f) {
                centroids[c * d + f] += V[f * n + i];
            }
        }
        for (int c = 0; c < k; ++c) {
            if (counts[c] > 0) {
                for (int f = 0; f < d; ++f) {
                    centroids[c * d + f] /= counts[c];
                }
            }
        }
    }
}

// ============================================================
// CPU spectral clustering using Eigen
// ============================================================

ClusterResult spectral_cluster_cpu(
    const double* h_X, int n, int d, int k,
    const Config& config
) {
    ClusterResult result;
    result.config = config;
    result.eigenvalues.resize(k);
    result.eigenvectors.resize(n * k);
    result.labels.resize(n, 0);

    Timer timer;
    double gamma = (config.gamma > 0) ? config.gamma : 1.0 / d;

    // Phase 1: Graph
    timer.start();
    std::vector<double> W(n * n), L(n * n);
    build_similarity_cpu(h_X, n, d, gamma, W.data());
    build_laplacian_cpu(W.data(), n, L.data());
    result.timing.time_graph_s = timer.stop();

    // Phase 2: Eigendecomposition via Eigen
    timer.start();
    {
        // map to Eigen matrix
        Eigen::Map<const Eigen::MatrixXd> L_mat(L.data(), n, n);

        // cast to target precision for the solve
        Eigen::MatrixXd L_work;
        if (config.precision == Precision::FP32) {
            Eigen::MatrixXf L_f = L_mat.cast<float>();
            // solve in float, convert back
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXf> solver(L_f);
            auto evals_f = solver.eigenvalues();
            auto evecs_f = solver.eigenvectors();
            for (int i = 0; i < k; ++i) {
                result.eigenvalues[i] = static_cast<double>(evals_f(i));
            }
            // copy k columns
            for (int j = 0; j < k; ++j) {
                for (int i = 0; i < n; ++i) {
                    result.eigenvectors[j * n + i] = static_cast<double>(evecs_f(i, j));
                }
            }
        } else {
            // FP64
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(L_mat);
            auto evals = solver.eigenvalues();
            auto evecs = solver.eigenvectors();
            for (int i = 0; i < k; ++i) {
                result.eigenvalues[i] = evals(i);
            }
            for (int j = 0; j < k; ++j) {
                for (int i = 0; i < n; ++i) {
                    result.eigenvectors[j * n + i] = evecs(i, j);
                }
            }
        }
    }
    result.timing.time_eigen_s = timer.stop();

    // Phase 3: Iterative refinement (CPU version)
    timer.start();
    if (config.refinement_steps > 0) {
        // Simple Rayleigh quotient iteration on CPU
        for (int step = 0; step < config.refinement_steps; ++step) {
            for (int idx = 0; idx < k; ++idx) {
                double* v = result.eigenvectors.data() + idx * n;
                double lambda = result.eigenvalues[idx];

                // residual r = L*v - lambda*v
                std::vector<double> r(n, 0.0);
                for (int i = 0; i < n; ++i) {
                    double Lv = 0.0;
                    for (int j = 0; j < n; ++j) {
                        Lv += L[i * n + j] * v[j];
                    }
                    r[i] = Lv - lambda * v[i];
                }

                // solve (L - lambda*I + reg*I) * delta = -r
                Eigen::MatrixXd A(n, n);
                for (int i = 0; i < n; ++i) {
                    for (int j = 0; j < n; ++j) {
                        A(i, j) = L[i * n + j];
                        if (i == j) A(i, j) -= lambda - 1e-10;
                    }
                }
                Eigen::VectorXd rhs(n);
                for (int i = 0; i < n; ++i) rhs(i) = -r[i];

                Eigen::VectorXd delta = A.partialPivLu().solve(rhs);

                // update
                double norm = 0.0;
                for (int i = 0; i < n; ++i) {
                    v[i] += delta(i);
                    norm += v[i] * v[i];
                }
                norm = std::sqrt(norm);
                if (norm > 1e-15) {
                    for (int i = 0; i < n; ++i) v[i] /= norm;
                }

                // Rayleigh quotient
                double vLv = 0.0;
                for (int i = 0; i < n; ++i) {
                    double Lv = 0.0;
                    for (int j = 0; j < n; ++j) Lv += L[i * n + j] * v[j];
                    vLv += v[i] * Lv;
                }
                result.eigenvalues[idx] = vLv;
            }
        }
    }
    result.timing.time_refinement_s = timer.stop();

    // Phase 4: K-means
    timer.start();
    {
        // normalise rows of eigenvector matrix
        std::vector<double> V_norm(n * k);
        std::memcpy(V_norm.data(), result.eigenvectors.data(), n * k * sizeof(double));
        for (int i = 0; i < n; ++i) {
            double row_norm = 0.0;
            for (int j = 0; j < k; ++j) {
                double val = V_norm[j * n + i];
                row_norm += val * val;
            }
            row_norm = std::sqrt(row_norm);
            if (row_norm > 1e-15) {
                for (int j = 0; j < k; ++j) {
                    V_norm[j * n + i] /= row_norm;
                }
            }
        }
        kmeans_cpu(V_norm.data(), n, k, k, 100, result.labels.data());
    }
    result.timing.time_kmeans_s = timer.stop();

    result.timing.time_total_s = result.timing.time_graph_s
                                + result.timing.time_eigen_s
                                + result.timing.time_refinement_s
                                + result.timing.time_kmeans_s;

    return result;
}

}  // namespace spectral
