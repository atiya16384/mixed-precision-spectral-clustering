/**
 * Iterative refinement of approximate eigenpairs on GPU.
 *
 * Given approximate (lambda_i, v_i) computed in reduced precision,
 * refine in FP64 using Rayleigh quotient iteration:
 *   1. Compute residual r = L*v - lambda*v in FP64
 *   2. Solve (L - lambda*I)*delta = -r via cuSOLVER
 *   3. Update v = v + delta, normalise
 *   4. Update lambda via Rayleigh quotient
 *
 * This is the core contribution: measuring whether refinement
 * recovers the accuracy lost by computing in FP32/FP16, and
 * at what cost relative to just computing in FP64 from the start.
 */

#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include "refinement.h"

#define CUDA_CHECK(call) do {                                           \
    cudaError_t err = (call);                                           \
    if (err != cudaSuccess) {                                           \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                   \
                __FILE__, __LINE__, cudaGetErrorString(err));           \
        exit(1);                                                        \
    }                                                                   \
} while(0)

namespace spectral {

__global__ void compute_residual_kernel(
    const double* __restrict__ L, const double* __restrict__ v,
    double lambda, int n, double* __restrict__ r
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    double Lv_i = 0.0;
    for (int j = 0; j < n; ++j) {
        Lv_i += L[i * n + j] * v[j];
    }
    r[i] = Lv_i - lambda * v[i];
}

__global__ void build_shifted_system(
    const double* __restrict__ L, double shift, double reg,
    int n, double* __restrict__ A
) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n) return;

    double val = L[i * n + j];
    if (i == j) val -= shift - reg;
    A[i * n + j] = val;
}

__global__ void update_eigenvector(
    double* __restrict__ v, const double* __restrict__ delta, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    v[i] += delta[i];
}

__global__ void normalise_vector(double* v, int n, double* norm_out) {
    // simple single-block reduction for norm
    extern __shared__ double sdata[];
    int tid = threadIdx.x;

    double local_sum = 0.0;
    for (int i = tid; i < n; i += blockDim.x) {
        local_sum += v[i] * v[i];
    }
    sdata[tid] = local_sum;
    __syncthreads();

    // reduce
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    double norm = sqrt(sdata[0]);
    if (tid == 0 && norm_out) *norm_out = norm;
    __syncthreads();

    // normalise
    if (norm > 1e-15) {
        for (int i = tid; i < n; i += blockDim.x) {
            v[i] /= norm;
        }
    }
}

__global__ void rayleigh_quotient(
    const double* __restrict__ L, const double* __restrict__ v,
    int n, double* __restrict__ lambda_out
) {
    // v^T L v — single block reduction
    extern __shared__ double sdata[];
    int tid = threadIdx.x;

    double local_sum = 0.0;
    for (int i = tid; i < n; i += blockDim.x) {
        double Lv_i = 0.0;
        for (int j = 0; j < n; ++j) {
            Lv_i += L[i * n + j] * v[j];
        }
        local_sum += v[i] * Lv_i;
    }
    sdata[tid] = local_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    if (tid == 0) *lambda_out = sdata[0];
}

void iterative_refinement_gpu(
    const double* d_L, int n,
    double* d_eigenvalues, double* d_eigenvectors, int k,
    int n_steps
) {
    cusolverDnHandle_t solver;
    cusolverDnCreate(&solver);

    double *d_A, *d_r, *d_v;
    int* d_pivot;
    int* d_info;
    double* d_lambda;

    CUDA_CHECK(cudaMalloc(&d_A, n * n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_r, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_v, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_pivot, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_info, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_lambda, sizeof(double)));

    // workspace for getrf/getrs
    int lwork = 0;
    cusolverDnDgetrf_bufferSize(solver, n, n, d_A, n, &lwork);
    double* d_work;
    CUDA_CHECK(cudaMalloc(&d_work, lwork * sizeof(double)));

    int threads = 256;
    int blocks_n = (n + threads - 1) / threads;
    dim3 block2d(16, 16);
    dim3 grid2d((n + 15) / 16, (n + 15) / 16);

    std::vector<double> h_lambda(1);

    for (int step = 0; step < n_steps; ++step) {
        for (int i = 0; i < k; ++i) {
            // pointer to i-th eigenvector (column-major: column i starts at i*n)
            double* d_vi = d_eigenvectors + i * n;

            // get current eigenvalue
            CUDA_CHECK(cudaMemcpy(h_lambda.data(), d_eigenvalues + i, sizeof(double), cudaMemcpyDeviceToHost));
            double lambda_i = h_lambda[0];

            // 1. Compute residual r = L*v - lambda*v
            compute_residual_kernel<<<blocks_n, threads>>>(d_L, d_vi, lambda_i, n, d_r);

            // 2. Build shifted system A = L - lambda*I + reg*I
            double reg = 1e-10;
            build_shifted_system<<<grid2d, block2d>>>(d_L, lambda_i, reg, n, d_A);

            // 3. Solve A * delta = -r (negate r in place)
            // negate r
            cublasDscal(nullptr, n, nullptr, d_r, 1);  // we'll do it manually
            // actually, just use a simple negation kernel or scale
            double neg_one = -1.0;
            cublasHandle_t blas;
            cublasCreate(&blas);
            cublasDscal(blas, n, &neg_one, d_r, 1);

            // LU factorisation
            cusolverDnDgetrf(solver, n, n, d_A, n, d_work, d_pivot, d_info);
            // solve
            cusolverDnDgetrs(solver, CUBLAS_OP_N, n, 1, d_A, n, d_pivot, d_r, n, d_info);
            // d_r now contains delta

            cublasDestroy(blas);

            // 4. Update: v = v + delta
            update_eigenvector<<<blocks_n, threads>>>(d_vi, d_r, n);

            // 5. Normalise
            normalise_vector<<<1, min(n, 1024), min(n, 1024) * sizeof(double)>>>(d_vi, n, nullptr);

            // 6. Update eigenvalue via Rayleigh quotient
            rayleigh_quotient<<<1, min(n, 1024), min(n, 1024) * sizeof(double)>>>(d_L, d_vi, n, d_lambda);
            CUDA_CHECK(cudaMemcpy(d_eigenvalues + i, d_lambda, sizeof(double), cudaMemcpyDeviceToDevice));
        }
    }

    cudaFree(d_A);
    cudaFree(d_r);
    cudaFree(d_v);
    cudaFree(d_pivot);
    cudaFree(d_info);
    cudaFree(d_lambda);
    cudaFree(d_work);
    cusolverDnDestroy(solver);
}

}  // namespace spectral
