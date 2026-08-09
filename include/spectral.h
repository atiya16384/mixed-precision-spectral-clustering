#pragma once

#include <vector>
#include <string>
#include <chrono>
#include <cstdint>

namespace spectral {

enum class Precision { FP64, FP32, FP16 };
enum class LaplacianType { DENSE, SPARSE };

struct Config {
    int n_samples = 1000;
    int n_features = 10;
    int n_clusters = 5;
    Precision precision = Precision::FP64;
    int refinement_steps = 0;
    LaplacianType laplacian = LaplacianType::DENSE;
    float gamma = -1.0f;  // -1 = auto (1/n_features)
    std::string data_path;
    std::string output_path = "results/gpu_results.csv";
    bool verbose = true;
};

struct TimingResult {
    double time_graph_s = 0.0;
    double time_eigen_s = 0.0;
    double time_refinement_s = 0.0;
    double time_kmeans_s = 0.0;
    double time_total_s = 0.0;
    size_t gpu_memory_bytes = 0;
};

struct ClusterResult {
    std::vector<int> labels;
    std::vector<double> eigenvalues;
    std::vector<double> eigenvectors;  // column-major, n x k
    TimingResult timing;
    Config config;
};

// Timer utility
class Timer {
public:
    void start() { start_ = std::chrono::high_resolution_clock::now(); }
    double stop() {
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = end - start_;
        return elapsed.count();
    }
private:
    std::chrono::high_resolution_clock::time_point start_;
};

// Data I/O
std::vector<double> load_npy_doubles(const std::string& path, int& rows, int& cols);
std::vector<int> load_npy_ints(const std::string& path, int& count);
void save_results_csv(const std::string& path, const ClusterResult& result);

// String conversion
std::string precision_to_string(Precision p);
Precision string_to_precision(const std::string& s);

}  // namespace spectral
