/**
 * GPU spectral clustering using cuSOLVER for eigendecomposition.
 *
 * Supports FP64 and FP32 precision modes. FP16 input is cast to FP32
 * for the eigensolve (cuSOLVER does not support FP16 eigensolver),
 * and iterative refinement recovers accuracy in FP64.
 */

#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

#include "spectral.h"
#include "graph.h"
#include "kmeans.h"
#include "refinement.h"

#define CUDA_CHECK(call) do {                                           \
    cudaError_t err = (call);                                           \
    if (err != cudaSuccess) {                                           \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                   \
                __FILE__, __LINE__, cudaGetErrorString(err));           \
        exit(1);                                                        \
    }                                                                   \
} while(0)

#define CUSOLVER_CHECK(call) do {                                       \
    cusolverStatus_t status = (call);                                   \
    if (status != CUSOLVER_STATUS_SUCCESS) {                            \
        fprintf(stderr, "cuSOLVER error at %s:%d: %d\n",               \
                __FILE__, __LINE__, (int)status);                       \
        exit(1);                                                        \
    }                                                                   \
} while(0)

namespace spectral {

// ============================================================
// FP64 eigendecomposition via cuSOLVER syevd
// ============================================================
static void eigen_gpu_fp64(
    double* d_L, int n, int k,
    double* h_eigenvalues, double* h_eigenvectors
) {
    cusolverDnHandle_t solver;
    CUSOLVER_CHECK(cusolverDnCreate(&solver));

    // query workspace
    int lwork = 0;
    cusolverEigMode_t jobz = CUSOLVER_EIG_MODE_VECTOR;
    cublasFillMode_t uplo = CUBLAS_FILL_MODE_LOWER;

    CUSOLVER_CHECK(cusolverDnDsyevd_bufferSize(solver, jobz, uplo, n, d_L, n, nullptr, &lwork));

    double* d_work;
    int* d_info;
    double* d_eigenvalues;
    CUDA_CHECK(cudaMalloc(&d_work, lwork * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_info, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_eigenvalues, n * sizeof(double)));

    // compute all eigenvalues and eigenvectors
    // d_L is overwritten with eigenvectors (column-major)
    CUSOLVER_CHECK(cusolverDnDsyevd(solver, jobz, uplo, n, d_L, n, d_eigenvalues, d_work, lwork, d_info));

    // copy k smallest eigenvalues and eigenvectors back
    CUDA_CHECK(cudaMemcpy(h_eigenvalues, d_eigenvalues, k * sizeof(double), cudaMemcpyDeviceToHost));
    // eigenvectors are columns of d_L; copy first k columns
    // d_L is column-major: column j starts at d_L + j*n
    CUDA_CHECK(cudaMemcpy(h_eigenvectors, d_L, n * k * sizeof(double), cudaMemcpyDeviceToHost));

    cudaFree(d_work);
    cudaFree(d_info);
    cudaFree(d_eigenvalues);
    cusolverDnDestroy(solver);
}

// ============================================================
// FP32 eigendecomposition via cuSOLVER ssyevd
// ============================================================
static void eigen_gpu_fp32(
    float* d_L_f, int n, int k,
    double* h_eigenvalues, double* h_eigenvectors
) {
    cusolverDnHandle_t solver;
    CUSOLVER_CHECK(cusolverDnCreate(&solver));

    int lwork = 0;
    cusolverEigMode_t jobz = CUSOLVER_EIG_MODE_VECTOR;
    cublasFillMode_t uplo = CUBLAS_FILL_MODE_LOWER;

    CUSOLVER_CHECK(cusolverDnSsyevd_bufferSize(solver, jobz, uplo, n, d_L_f, n, nullptr, &lwork));

    float* d_work;
    int* d_info;
    float* d_eigenvalues_f;
    CUDA_CHECK(cudaMalloc(&d_work, lwork * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_info, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_eigenvalues_f, n * sizeof(float)));

    CUSOLVER_CHECK(cusolverDnSsyevd(solver, jobz, uplo, n, d_L_f, n, d_eigenvalues_f, d_work, lwork, d_info));

    // copy back and upcast to double
    std::vector<float> h_eig_f(k), h_vec_f(n * k);
    CUDA_CHECK(cudaMemcpy(h_eig_f.data(), d_eigenvalues_f, k * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vec_f.data(), d_L_f, n * k * sizeof(float), cudaMemcpyDeviceToHost));

    for (int i = 0; i < k; ++i) h_eigenvalues[i] = (double)h_eig_f[i];
    for (int i = 0; i < n * k; ++i) h_eigenvectors[i] = (double)h_vec_f[i];

    cudaFree(d_work);
    cudaFree(d_info);
    cudaFree(d_eigenvalues_f);
    cusolverDnDestroy(solver);
}

// ============================================================
// Row-normalise eigenvector matrix kernel
// ============================================================
__global__ void normalise_rows_kernel(double* V, int n, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    double norm_sq = 0.0;
    for (int j = 0; j < k; ++j) {
        double val = V[j * n + i];  // column-major
        norm_sq += val * val;
    }
    double inv_norm = (norm_sq > 1e-15) ? rsqrt(norm_sq) : 0.0;
    for (int j = 0; j < k; ++j) {
        V[j * n + i] *= inv_norm;
    }
}

// ============================================================
// Main entry point
// ============================================================
ClusterResult spectral_cluster_gpu(
    const double* h_X, int n, int d, int k,
    const Config& config
) {
    ClusterResult result;
    result.config = config;
    result.eigenvalues.resize(k);
    result.eigenvectors.resize(n * k);
    result.labels.resize(n);

    Timer timer;
    double gamma = (config.gamma > 0) ? config.gamma : 1.0 / d;

    // ---- Phase 1: Graph construction ----
    timer.start();

    double *d_X, *d_W, *d_L;
    CUDA_CHECK(cudaMalloc(&d_X, n * d * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_W, n * n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_L, n * n * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_X, h_X, n * d * sizeof(double), cudaMemcpyHostToDevice));

    if (config.precision == Precision::FP32 || config.precision == Precision::FP16) {
        // Build graph in FP32
        float *d_X_f, *d_W_f, *d_L_f;
        CUDA_CHECK(cudaMalloc(&d_X_f, n * d * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_W_f, n * n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_L_f, n * n * sizeof(float)));

        // downcast X to float
        std::vector<float> h_X_f(n * d);
        for (int i = 0; i < n * d; ++i) h_X_f[i] = (float)h_X[i];
        CUDA_CHECK(cudaMemcpy(d_X_f, h_X_f.data(), n * d * sizeof(float), cudaMemcpyHostToDevice));

        build_similarity_gpu_fp32(d_X_f, n, d, (float)gamma, d_W_f);
        build_laplacian_gpu_fp32(d_W_f, n, d_L_f);

        result.timing.time_graph_s = timer.stop();

        // ---- Phase 2: Eigendecomposition in FP32 ----
        timer.start();
        eigen_gpu_fp32(d_L_f, n, k, result.eigenvalues.data(), result.eigenvectors.data());
        result.timing.time_eigen_s = timer.stop();

        cudaFree(d_X_f);
        cudaFree(d_W_f);
        cudaFree(d_L_f);
    } else {
        // FP64 path
        build_similarity_gpu(d_X, n, d, gamma, d_W);
        build_laplacian_gpu(d_W, n, d_L);
        result.timing.time_graph_s = timer.stop();

        // ---- Phase 2: Eigendecomposition in FP64 ----
        timer.start();
        // make a copy since syevd overwrites
        double* d_L_copy;
        CUDA_CHECK(cudaMalloc(&d_L_copy, n * n * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(d_L_copy, d_L, n * n * sizeof(double), cudaMemcpyDeviceToDevice));
        eigen_gpu_fp64(d_L_copy, n, k, result.eigenvalues.data(), result.eigenvectors.data());
        result.timing.time_eigen_s = timer.stop();
        cudaFree(d_L_copy);
    }

    // ---- Phase 3: Iterative refinement ----
    timer.start();
    if (config.refinement_steps > 0) {
        // Upload L and eigenpairs to GPU for refinement
        double *d_evals, *d_evecs;
        CUDA_CHECK(cudaMalloc(&d_evals, k * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_evecs, n * k * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(d_evals, result.eigenvalues.data(), k * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_evecs, result.eigenvectors.data(), n * k * sizeof(double), cudaMemcpyHostToDevice));

        // Rebuild FP64 Laplacian for refinement if we built in FP32
        if (config.precision != Precision::FP64) {
            build_similarity_gpu(d_X, n, d, gamma, d_W);
            build_laplacian_gpu(d_W, n, d_L);
        }

        iterative_refinement_gpu(d_L, n, d_evals, d_evecs, k, config.refinement_steps);

        CUDA_CHECK(cudaMemcpy(result.eigenvalues.data(), d_evals, k * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(result.eigenvectors.data(), d_evecs, n * k * sizeof(double), cudaMemcpyDeviceToHost));

        cudaFree(d_evals);
        cudaFree(d_evecs);
    }
    result.timing.time_refinement_s = timer.stop();

    // ---- Phase 4: K-means on spectral embedding ----
    timer.start();
    {
        // Upload eigenvectors, normalise rows, run K-means
        double* d_V;
        int* d_labels;
        CUDA_CHECK(cudaMalloc(&d_V, n * k * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_labels, n * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_V, result.eigenvectors.data(), n * k * sizeof(double), cudaMemcpyHostToDevice));

        int threads = 256;
        int blocks = (n + threads - 1) / threads;
        normalise_rows_kernel<<<blocks, threads>>>(d_V, n, k);

        kmeans_gpu(d_V, n, k, k, 100, d_labels);

        CUDA_CHECK(cudaMemcpy(result.labels.data(), d_labels, n * sizeof(int), cudaMemcpyDeviceToHost));

        cudaFree(d_V);
        cudaFree(d_labels);
    }
    result.timing.time_kmeans_s = timer.stop();

    result.timing.time_total_s = result.timing.time_graph_s
                                + result.timing.time_eigen_s
                                + result.timing.time_refinement_s
                                + result.timing.time_kmeans_s;

    // memory tracking
    size_t free_mem, total_mem;
    cudaMemGetInfo(&free_mem, &total_mem);
    result.timing.gpu_memory_bytes = total_mem - free_mem;

    cudaFree(d_X);
    cudaFree(d_W);
    cudaFree(d_L);

    return result;
}

}  // namespace spectral
