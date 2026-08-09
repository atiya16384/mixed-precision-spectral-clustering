#pragma once

#include "spectral.h"

namespace spectral {

// CPU K-means
void kmeans_cpu(const double* V, int n, int k, int d, int max_iter, int* labels);

#ifdef __CUDACC__
// GPU K-means
void kmeans_gpu(const double* d_V, int n, int k, int d, int max_iter, int* d_labels);
void kmeans_gpu_fp32(const float* d_V, int n, int k, int d, int max_iter, int* d_labels);
#endif

}  // namespace spectral
