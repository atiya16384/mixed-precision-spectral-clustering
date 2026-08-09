#!/usr/bin/env bash
# Run the full experimental matrix for the paper.
# Usage: ./scripts/run_experiments.sh [--cpu-only] [--max-n 100000]

set -euo pipefail

CPU_ONLY=false
MAX_N=100000
BUILD_DIR="build"
DATA_DIR="data"
RESULTS_DIR="results"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cpu-only) CPU_ONLY=true; shift ;;
        --max-n) MAX_N="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

echo "============================================"
echo " Mixed-Precision Spectral Clustering"
echo " Experimental Sweep"
echo "============================================"
echo "CPU only: $CPU_ONLY"
echo "Max n:    $MAX_N"
echo ""

# 1. Generate datasets
echo "--- Generating datasets ---"
python python/generate_data.py --output-dir "$DATA_DIR" --sizes 1000 10000 100000

# 2. Build C++ / CUDA
echo ""
echo "--- Building ---"
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"
if [ "$CPU_ONLY" = true ]; then
    cmake .. -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=OFF
else
    cmake .. -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON
fi
make -j"$(nproc)"
cd ..

# 3. Run Python baseline
echo ""
echo "--- Python CPU baseline ---"
python python/benchmark_runner.py --data-dir "$DATA_DIR" --output "$RESULTS_DIR/cpu_baseline_python.csv" --max-n "$MAX_N"

# 4. Run C++/CUDA sweep
echo ""
echo "--- C++/CUDA sweep ---"
mkdir -p "$RESULTS_DIR"

CPU_FLAG=""
if [ "$CPU_ONLY" = true ]; then
    CPU_FLAG="--cpu"
fi

for dataset in "$DATA_DIR"/*_X.npy; do
    # extract n from filename
    n=$(echo "$dataset" | grep -oP 'n\K[0-9]+')
    if [ "$n" -gt "$MAX_N" ]; then
        echo "Skipping $dataset (n=$n > $MAX_N)"
        continue
    fi

    # extract k
    k=$(echo "$dataset" | grep -oP 'k\K[0-9]+' || echo "2")

    echo ""
    echo "=== Dataset: $(basename "$dataset") (n=$n, k=$k) ==="

    "$BUILD_DIR/spectral_cluster" \
        --data "$dataset" \
        --k "$k" \
        --sweep \
        --output "$RESULTS_DIR/gpu_results.csv" \
        $CPU_FLAG
done

# 5. Generate figures
echo ""
echo "--- Generating figures ---"
python python/plot_results.py --input "$RESULTS_DIR/cpu_baseline_python.csv" --output-dir "$RESULTS_DIR/figures_python"

if [ -f "$RESULTS_DIR/gpu_results.csv" ]; then
    python python/plot_results.py --input "$RESULTS_DIR/gpu_results.csv" --output-dir "$RESULTS_DIR/figures_gpu"
fi

echo ""
echo "============================================"
echo " Done. Results in $RESULTS_DIR/"
echo "============================================"
