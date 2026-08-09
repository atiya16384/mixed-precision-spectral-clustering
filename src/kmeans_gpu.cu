/**
 * Simple GPU K-means for the final spectral clustering assignment step.
 *
 * This is not the bottleneck — the eigensolve is — so a straightforward
 * implementation suffices. For production, cuML's K-means would be faster.
 */

#include <cuda_runtime.h>
#include <cfloat>
#include <cstdio>
#include "kmeans.h"

namespace spectral {

__global__ void assign_clusters(
    const double* __restrict__ V, const double* __restrict__ centroids,
    int n, int k, int d, int* __restrict__ labels
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    double best_dist = DBL_MAX;
    int best_label = 0;
    for (int c = 0; c < k; ++c) {
        double dist = 0.0;
        for (int f = 0; f < d; ++f) {
            double diff = V[f * n + i] - centroids[c * d + f];  // V is col-major
            dist += diff * diff;
        }
        if (dist < best_dist) {
            best_dist = dist;
            best_label = c;
        }
    }
    labels[i] = best_label;
}

__global__ void clear_centroids(double* centroids, int* counts, int k, int d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < k * d) centroids[idx] = 0.0;
    if (idx < k) counts[idx] = 0;
}

__global__ void accumulate_centroids(
    const double* __restrict__ V, const int* __restrict__ labels,
    double* __restrict__ centroids, int* __restrict__ counts,
    int n, int k, int d
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    int c = labels[i];
    atomicAdd(&counts[c], 1);
    for (int f = 0; f < d; ++f) {
        atomicAdd(&centroids[c * d + f], V[f * n + i]);
    }
}

__global__ void divide_centroids(double* centroids, const int* counts, int k, int d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k * d) return;
    int c = idx / d;
    if (counts[c] > 0) {
        centroids[idx] /= (double)counts[c];
    }
}

void kmeans_gpu(const double* d_V, int n, int k, int d, int max_iter, int* d_labels) {
    double* d_centroids;
    int* d_counts;
    cudaMalloc(&d_centroids, k * d * sizeof(double));
    cudaMalloc(&d_counts, k * sizeof(int));

    // initialise centroids from first k points
    // V is column-major (d columns, each of length n), so we need to gather
    std::vector<double> h_init(k * d);
    std::vector<double> h_V(n * d);
    cudaMemcpy(h_V.data(), d_V, n * d * sizeof(double), cudaMemcpyDeviceToHost);
    for (int c = 0; c < k; ++c) {
        for (int f = 0; f < d; ++f) {
            h_init[c * d + f] = h_V[f * n + c];  // col-major to row-major
        }
    }
    cudaMemcpy(d_centroids, h_init.data(), k * d * sizeof(double), cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks_n = (n + threads - 1) / threads;
    int blocks_kd = (k * d + threads - 1) / threads;

    for (int iter = 0; iter < max_iter; ++iter) {
        // assign
        assign_clusters<<<blocks_n, threads>>>(d_V, d_centroids, n, k, d, d_labels);

        // update centroids
        clear_centroids<<<blocks_kd, threads>>>(d_centroids, d_counts, k, d);
        accumulate_centroids<<<blocks_n, threads>>>(d_V, d_labels, d_centroids, d_counts, n, k, d);
        divide_centroids<<<blocks_kd, threads>>>(d_centroids, d_counts, k, d);

        cudaDeviceSynchronize();
    }

    cudaFree(d_centroids);
    cudaFree(d_counts);
}

}  // namespace spectral
