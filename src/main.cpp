/**
 * Mixed-Precision Spectral Clustering — main entry point.
 *
 * Usage:
 *   ./spectral_cluster --data data/blobs_n1000_k5_d10_X.npy --k 5 --precision fp32 --refine 2
 *   ./spectral_cluster --data data/blobs_n1000_k5_d10_X.npy --k 5 --sweep
 *   ./spectral_cluster --data data/blobs_n1000_k5_d10_X.npy --k 5 --cpu
 */

#include <iostream>
#include <string>
#include <vector>
#include <cstring>

#include "spectral.h"

// forward declarations
namespace spectral {
    ClusterResult spectral_cluster_cpu(const double* X, int n, int d, int k, const Config& config);
#ifdef USE_CUDA
    ClusterResult spectral_cluster_gpu(const double* X, int n, int d, int k, const Config& config);
#endif
}

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog << " [options]\n"
              << "\nRequired:\n"
              << "  --data PATH       Path to input data .npy file (float64, n x d)\n"
              << "  --k INT           Number of clusters\n"
              << "\nOptional:\n"
              << "  --precision STR   fp64 | fp32 | fp16 (default: fp64)\n"
              << "  --refine INT      Iterative refinement steps (default: 0)\n"
              << "  --output PATH     Output CSV path (default: results/gpu_results.csv)\n"
              << "  --cpu             Force CPU-only mode (uses Eigen)\n"
              << "  --sweep           Run all precision/refinement combinations\n"
              << "  --gamma FLOAT     RBF kernel parameter (default: 1/d)\n"
              << "  --verbose         Print detailed output\n"
              << "  --help            Show this message\n";
}

int main(int argc, char** argv) {
    spectral::Config config;
    bool use_cpu = false;
    bool sweep = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--data" && i + 1 < argc) config.data_path = argv[++i];
        else if (arg == "--k" && i + 1 < argc) config.n_clusters = std::stoi(argv[++i]);
        else if (arg == "--precision" && i + 1 < argc) config.precision = spectral::string_to_precision(argv[++i]);
        else if (arg == "--refine" && i + 1 < argc) config.refinement_steps = std::stoi(argv[++i]);
        else if (arg == "--output" && i + 1 < argc) config.output_path = argv[++i];
        else if (arg == "--gamma" && i + 1 < argc) config.gamma = std::stof(argv[++i]);
        else if (arg == "--cpu") use_cpu = true;
        else if (arg == "--sweep") sweep = true;
        else if (arg == "--verbose") config.verbose = true;
        else if (arg == "--help") { print_usage(argv[0]); return 0; }
        else { std::cerr << "Unknown argument: " << arg << "\n"; print_usage(argv[0]); return 1; }
    }

    if (config.data_path.empty()) {
        std::cerr << "Error: --data is required\n";
        print_usage(argv[0]);
        return 1;
    }

    // load data
    int n, d;
    std::vector<double> X = spectral::load_npy_doubles(config.data_path, n, d);
    config.n_samples = n;
    config.n_features = d;

    std::cout << "Loaded: n=" << n << ", d=" << d << ", k=" << config.n_clusters << "\n";

    // load ground-truth labels if available (for quality eval in post-processing)
    std::string label_path = config.data_path;
    auto pos = label_path.rfind("_X.npy");
    if (pos != std::string::npos) {
        label_path.replace(pos, 6, "_y.npy");
    }

    auto run_one = [&](spectral::Precision prec, int refine_steps) {
        config.precision = prec;
        config.refinement_steps = refine_steps;

        std::cout << "\n--- " << spectral::precision_to_string(prec)
                  << ", refine=" << refine_steps << " ---\n";

        spectral::ClusterResult result;

        if (use_cpu) {
            result = spectral::spectral_cluster_cpu(X.data(), n, d, config.n_clusters, config);
        } else {
#ifdef USE_CUDA
            result = spectral::spectral_cluster_gpu(X.data(), n, d, config.n_clusters, config);
#else
            std::cout << "CUDA not available, falling back to CPU\n";
            result = spectral::spectral_cluster_cpu(X.data(), n, d, config.n_clusters, config);
#endif
        }

        std::cout << "Timing:\n"
                  << "  Graph:      " << result.timing.time_graph_s << "s\n"
                  << "  Eigensolve: " << result.timing.time_eigen_s << "s\n"
                  << "  Refinement: " << result.timing.time_refinement_s << "s\n"
                  << "  K-means:    " << result.timing.time_kmeans_s << "s\n"
                  << "  Total:      " << result.timing.time_total_s << "s\n";

        if (result.timing.gpu_memory_bytes > 0) {
            std::cout << "  GPU memory: " << result.timing.gpu_memory_bytes / (1024.0 * 1024.0) << " MB\n";
        }

        spectral::save_results_csv(config.output_path, result);

        // save labels for post-processing quality evaluation
        // (quality metrics computed in Python for consistency)
        std::string labels_out = config.output_path;
        pos = labels_out.rfind(".csv");
        if (pos != std::string::npos) {
            labels_out.replace(pos, 4,
                "_labels_" + spectral::precision_to_string(prec) +
                "_r" + std::to_string(refine_steps) + ".bin");
        }
        std::ofstream lf(labels_out, std::ios::binary);
        lf.write(reinterpret_cast<const char*>(result.labels.data()), n * sizeof(int));
        std::cout << "Labels saved to " << labels_out << "\n";
    };

    if (sweep) {
        // full experimental sweep
        using P = spectral::Precision;
        struct RunConfig { P prec; int steps; };
        std::vector<RunConfig> runs = {
            {P::FP64, 0},
            {P::FP32, 0}, {P::FP32, 1}, {P::FP32, 2}, {P::FP32, 5},
            {P::FP16, 0}, {P::FP16, 1}, {P::FP16, 2}, {P::FP16, 5},
        };
        for (auto& rc : runs) {
            run_one(rc.prec, rc.steps);
        }
    } else {
        run_one(config.precision, config.refinement_steps);
    }

    std::cout << "\nDone.\n";
    return 0;
}
