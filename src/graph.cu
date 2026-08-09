/**
 * GPU kernels for similarity matrix and Laplacian construction.
 *
 * The similarity computation is O(n^2 * d) and embarrassingly parallel
 * across (i,j) pairs — this is typically the first bottleneck to hit
 * at large n, and the first place mixed precision matters.
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include "graph.h"

namespace spectral {

// ============================================================
// Pairwise RBF similarity: W[i,j] = exp(-gamma * ||x_i - x_j||^2)
// ============================================================

__global__ void similarity_kernel_fp64(
    const double* __restrict__ X, int n, int d, double gamma, double* __restrict__ W
) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n) return;

    double dist_sq = 0.0;
    for (int f = 0; f < d; ++f) {
        double diff = X[i * d + f] - X[j * d + f];
        dist_sq += diff * diff;
    }
    W[i * n + j] = exp(-gamma * dist_sq);
}

__global__ void similarity_kernel_fp32(
    const float* __restrict__ X, int n, int d, float gamma, float* __restrict__ W
) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n) return;

    float dist_sq = 0.0f;
    for (int f = 0; f < d; ++f) {
        float diff = X[i * d + f] - X[j * d + f];
        dist_sq += diff * diff;
    }
    W[i * n + j] = expf(-gamma * dist_sq);
}

void build_similarity_gpu(const double* d_X, int n, int d, double gamma, double* d_W) {
    dim3 block(16, 16);
    dim3 grid((n + block.x - 1) / block.x, (n + block.y - 1) / block.y);
    similarity_kernel_fp64<<<grid, block>>>(d_X, n, d, gamma, d_W);
    cudaDeviceSynchronize();
}

void build_similarity_gpu_fp32(const float* d_X, int n, int d, float gamma, float* d_W) {
    dim3 block(16, 16);
    dim3 grid((n + block.x - 1) / block.x, (n + block.y - 1) / block.y);
    similarity_kernel_fp32<<<grid, block>>>(d_X, n, d, gamma, d_W);
    cudaDeviceSynchronize();
}

// ============================================================
// Normalised Laplacian: L_sym = I - D^{-1/2} W D^{-1/2}
// ============================================================

__global__ void compute_degree_fp64(const double* W, int n, double* D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double sum = 0.0;
    for (int j = 0; j < n; ++j) {
        sum += W[i * n + j];
    }
    D[i] = sum;
}

__global__ void build_normalised_laplacian_fp64(
    const double* W, const double* D, int n, double* L
) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n) return;

    double d_i_inv_sqrt = (D[i] > 1e-15) ? rsqrt(D[i]) : 0.0;
    double d_j_inv_sqrt = (D[j] > 1e-15) ? rsqrt(D[j]) : 0.0;

    double val = -d_i_inv_sqrt * W[i * n + j] * d_j_inv_sqrt;
    if (i == j) val += 1.0;
    L[i * n + j] = val;
}

void build_laplacian_gpu(double* d_W, int n, double* d_L) {
    double* d_D;
    cudaMalloc(&d_D, n * sizeof(double));

    int threads = 256;
    int blocks_1d = (n + threads - 1) / threads;
    compute_degree_fp64<<<blocks_1d, threads>>>(d_W, n, d_D);

    dim3 block2d(16, 16);
    dim3 grid2d((n + 15) / 16, (n + 15) / 16);
    build_normalised_laplacian_fp64<<<grid2d, block2d>>>(d_W, d_D, n, d_L);

    cudaDeviceSynchronize();
    cudaFree(d_D);
}

// FP32 versions
__global__ void compute_degree_fp32(const float* W, int n, float* D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sum = 0.0f;
    for (int j = 0; j < n; ++j) {
        sum += W[i * n + j];
    }
    D[i] = sum;
}

__global__ void build_normalised_laplacian_fp32(
    const float* W, const float* D, int n, float* L
) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n) return;

    float d_i_inv_sqrt = (D[i] > 1e-7f) ? rsqrtf(D[i]) : 0.0f;
    float d_j_inv_sqrt = (D[j] > 1e-7f) ? rsqrtf(D[j]) : 0.0f;

    float val = -d_i_inv_sqrt * W[i * n + j] * d_j_inv_sqrt;
    if (i == j) val += 1.0f;
    L[i * n + j] = val;
}

void build_laplacian_gpu_fp32(float* d_W, int n, float* d_L) {
    float* d_D;
    cudaMalloc(&d_D, n * sizeof(float));

    int threads = 256;
    int blocks_1d = (n + threads - 1) / threads;
    compute_degree_fp32<<<blocks_1d, threads>>>(d_W, n, d_D);

    dim3 block2d(16, 16);
    dim3 grid2d((n + 15) / 16, (n + 15) / 16);
    build_normalised_laplacian_fp32<<<grid2d, block2d>>>(d_W, d_D, n, d_L);

    cudaDeviceSynchronize();
    cudaFree(d_D);
}

}  // namespace spectral
