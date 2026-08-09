/**
 * Utility functions: data I/O, CSV output, string conversions.
 *
 * Note: .npy reading supports only C-contiguous float64/int32/int64 arrays.
 * For anything fancier, use the Python baseline or convert with numpy first.
 */

#include "spectral.h"
#include <fstream>
#include <sstream>
#include <cstring>
#include <cstdint>
#include <stdexcept>
#include <iostream>
#include <sys/stat.h>

namespace spectral {

// ============================================================
// Minimal .npy reader (handles float64 and int32/int64)
// ============================================================

static void parse_npy_header(
    std::ifstream& f, std::string& dtype, bool& fortran_order,
    std::vector<int>& shape
) {
    // magic: \x93NUMPY
    char magic[6];
    f.read(magic, 6);
    if (magic[0] != '\x93' || std::string(magic + 1, 5) != "NUMPY") {
        throw std::runtime_error("Not a .npy file");
    }

    // version
    uint8_t major, minor;
    f.read(reinterpret_cast<char*>(&major), 1);
    f.read(reinterpret_cast<char*>(&minor), 1);

    // header length
    uint32_t header_len = 0;
    if (major == 1) {
        uint16_t hl;
        f.read(reinterpret_cast<char*>(&hl), 2);
        header_len = hl;
    } else {
        f.read(reinterpret_cast<char*>(&header_len), 4);
    }

    // header string (Python dict)
    std::string header(header_len, '\0');
    f.read(&header[0], header_len);

    // parse dtype
    auto pos = header.find("'descr': '");
    if (pos == std::string::npos) pos = header.find("\"descr\": \"");
    if (pos != std::string::npos) {
        auto start = header.find('\'', pos + 9);
        if (start == std::string::npos) start = header.find('"', pos + 9);
        auto end = header.find_first_of("'\"", start + 1);
        dtype = header.substr(start + 1, end - start - 1);
    }

    // parse fortran_order
    fortran_order = (header.find("True") != std::string::npos &&
                     header.find("fortran_order") != std::string::npos &&
                     header.find("fortran_order': True") != std::string::npos);

    // parse shape
    pos = header.find("'shape': (");
    if (pos == std::string::npos) pos = header.find("\"shape\": (");
    if (pos != std::string::npos) {
        auto start = header.find('(', pos) + 1;
        auto end = header.find(')', start);
        std::string shape_str = header.substr(start, end - start);
        std::istringstream ss(shape_str);
        std::string token;
        while (std::getline(ss, token, ',')) {
            token.erase(0, token.find_first_not_of(" "));
            token.erase(token.find_last_not_of(" ") + 1);
            if (!token.empty()) {
                shape.push_back(std::stoi(token));
            }
        }
    }
}

std::vector<double> load_npy_doubles(const std::string& path, int& rows, int& cols) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        throw std::runtime_error("Cannot open file: " + path);
    }

    std::string dtype;
    bool fortran_order;
    std::vector<int> shape;
    parse_npy_header(f, dtype, fortran_order, shape);

    if (shape.size() == 1) {
        rows = shape[0];
        cols = 1;
    } else if (shape.size() == 2) {
        rows = shape[0];
        cols = shape[1];
    } else {
        throw std::runtime_error("Expected 1D or 2D array, got " +
                                 std::to_string(shape.size()) + "D");
    }

    int n_elements = rows * cols;
    std::vector<double> data(n_elements);

    if (dtype == "<f8" || dtype == "float64") {
        f.read(reinterpret_cast<char*>(data.data()), n_elements * sizeof(double));
    } else if (dtype == "<f4" || dtype == "float32") {
        std::vector<float> tmp(n_elements);
        f.read(reinterpret_cast<char*>(tmp.data()), n_elements * sizeof(float));
        for (int i = 0; i < n_elements; ++i) data[i] = static_cast<double>(tmp[i]);
    } else {
        throw std::runtime_error("Unsupported dtype for doubles: " + dtype);
    }

    return data;
}

std::vector<int> load_npy_ints(const std::string& path, int& count) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        throw std::runtime_error("Cannot open file: " + path);
    }

    std::string dtype;
    bool fortran_order;
    std::vector<int> shape;
    parse_npy_header(f, dtype, fortran_order, shape);

    count = 1;
    for (auto s : shape) count *= s;

    std::vector<int> data(count);

    if (dtype == "<i4" || dtype == "int32") {
        std::vector<int32_t> tmp(count);
        f.read(reinterpret_cast<char*>(tmp.data()), count * sizeof(int32_t));
        for (int i = 0; i < count; ++i) data[i] = static_cast<int>(tmp[i]);
    } else if (dtype == "<i8" || dtype == "int64") {
        std::vector<int64_t> tmp(count);
        f.read(reinterpret_cast<char*>(tmp.data()), count * sizeof(int64_t));
        for (int i = 0; i < count; ++i) data[i] = static_cast<int>(tmp[i]);
    } else {
        throw std::runtime_error("Unsupported dtype for ints: " + dtype);
    }

    return data;
}

// ============================================================
// CSV output
// ============================================================

static void ensure_dir(const std::string& path) {
    auto pos = path.find_last_of('/');
    if (pos != std::string::npos) {
        std::string dir = path.substr(0, pos);
        mkdir(dir.c_str(), 0755);
    }
}

void save_results_csv(const std::string& path, const ClusterResult& result) {
    ensure_dir(path);

    bool file_exists = false;
    {
        std::ifstream check(path);
        file_exists = check.good();
    }

    std::ofstream f(path, std::ios::app);
    if (!file_exists) {
        f << "n_samples,n_features,n_clusters,precision,refinement_steps,"
          << "laplacian,time_total,time_graph,time_eigen,time_refinement,"
          << "time_kmeans,gpu_memory_mb\n";
    }

    f << result.config.n_samples << ","
      << result.config.n_features << ","
      << result.config.n_clusters << ","
      << precision_to_string(result.config.precision) << ","
      << result.config.refinement_steps << ","
      << (result.config.laplacian == LaplacianType::DENSE ? "dense" : "sparse") << ","
      << result.timing.time_total_s << ","
      << result.timing.time_graph_s << ","
      << result.timing.time_eigen_s << ","
      << result.timing.time_refinement_s << ","
      << result.timing.time_kmeans_s << ","
      << (result.timing.gpu_memory_bytes / (1024.0 * 1024.0)) << "\n";

    f.close();
    std::cout << "Results appended to " << path << std::endl;
}

// ============================================================
// String conversions
// ============================================================

std::string precision_to_string(Precision p) {
    switch (p) {
        case Precision::FP64: return "fp64";
        case Precision::FP32: return "fp32";
        case Precision::FP16: return "fp16";
    }
    return "unknown";
}

Precision string_to_precision(const std::string& s) {
    if (s == "fp64") return Precision::FP64;
    if (s == "fp32") return Precision::FP32;
    if (s == "fp16") return Precision::FP16;
    throw std::runtime_error("Unknown precision: " + s);
}

}  // namespace spectral
