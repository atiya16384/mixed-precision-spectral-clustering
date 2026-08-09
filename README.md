# Mixed-Precision Spectral Clustering on GPU

**Research question:** Does mixed-precision arithmetic with iterative refinement preserve spectral clustering quality at scale on GPU, and at what problem size and precision configuration does the accuracy–runtime trade-off break?

## Project Structure

```
├── python/                  # Python baseline and evaluation
│   ├── baseline.py          # scikit-learn spectral clustering baseline with timing
│   ├── generate_data.py     # Synthetic dataset generation
│   ├── evaluate.py          # Quality metrics (NMI, ARI, eigenvalue residuals)
│   ├── benchmark_runner.py  # Full experimental matrix runner
│   └── plot_results.py      # Publication-quality figures
├── src/                     # C++ and CUDA source
│   ├── main.cpp             # Entry point and CLI
│   ├── spectral_cpu.cpp     # CPU spectral clustering (Eigen library)
│   ├── spectral_gpu.cu      # CUDA spectral clustering (cuSOLVER/cuBLAS)
│   ├── graph.cu             # Graph construction kernels (similarity + Laplacian)
│   ├── kmeans_gpu.cu        # GPU K-means for final assignment
│   ├── refinement.cu        # Iterative refinement routines
│   └── utils.cpp            # I/O, timing, metric computation
├── include/                 # Headers
│   ├── spectral.h           # Common types and interfaces
│   ├── graph.h              # Graph construction
│   ├── kmeans.h             # K-means interface
│   ├── refinement.h         # Iterative refinement
│   └── utils.h              # Utilities
├── scripts/                 # Experiment automation
│   ├── run_experiments.sh   # Full experimental sweep
│   └── profile.sh           # Nsight profiling commands
├── data/                    # Generated datasets (gitignored)
├── results/                 # Benchmark outputs (gitignored)
├── CMakeLists.txt           # Build system
├── requirements.txt         # Python dependencies
└── README.md
```

## Quick Start

### Python baseline (no GPU required)
```bash
pip install -r requirements.txt
python python/generate_data.py
python python/baseline.py
```

### C++/CUDA build
```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
./spectral_cluster --help
```

## Experimental Matrix

| Variable | Levels |
|---|---|
| Precision | FP64, FP32, FP16+FP32 accum, FP16+FP64 refinement |
| Refinement steps | 0, 1, 2, 5 |
| Problem size (n) | 1000, 10000, 100000, 500000, 1000000 |
| Clusters (k) | 5, 10, 50 |
| Dimensions (d) | 10, 50, 100 |
| Laplacian | Dense, sparse |

## Metrics

- **NMI** (Normalised Mutual Information) — cluster quality vs ground truth
- **ARI** (Adjusted Rand Index) — cluster quality, chance-corrected
- **Eigenvalue relative residual** — numerical accuracy
- **Wall-clock time** — end-to-end and per-phase
- **GPU memory peak**
- **Refinement cost ratio** — time in refinement / time saved by reduced precision

## License

MIT
