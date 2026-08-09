#pragma once

#include "spectral.h"

namespace spectral {

// CPU iterative refinement
void iterative_refinement_cpu(
    const double* L, int n,
    double* eigenvalues, double* eigenvectors, int k,
    int n_steps
);

#ifdef __CUDACC__
// GPU iterative refinement
void iterative_refinement_gpu(
    const double* d_L, int n,
    double* d_eigenvalues, double* d_eigenvectors, int k,
    int n_steps
);
#endif

}  // namespace spectral
