#pragma once

#include "spectral.h"

namespace spectral {

// CPU graph construction
void build_similarity_cpu(const double* X, int n, int d, double gamma, double* W);
void build_laplacian_cpu(const double* W, int n, double* L);

#ifdef __CUDACC__
// GPU graph construction
void build_similarity_gpu(const double* d_X, int n, int d, double gamma, double* d_W);
void build_similarity_gpu_fp32(const float* d_X, int n, int d, float gamma, float* d_W);
void build_laplacian_gpu(double* d_W, int n, double* d_L);
void build_laplacian_gpu_fp32(float* d_W, int n, float* d_L);
#endif

}  // namespace spectral
