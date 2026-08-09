#!/usr/bin/env bash
# GPU profiling with Nsight Systems and Nsight Compute.
# Run after building with CUDA enabled.
#
# Usage: ./scripts/profile.sh data/blobs_n10000_k5_d10_X.npy 5

set -euo pipefail

DATA="${1:?Usage: $0 <data.npy> <k>}"
K="${2:?Usage: $0 <data.npy> <k>}"
BUILD_DIR="build"
PROFILE_DIR="results/profiles"
mkdir -p "$PROFILE_DIR"

BINARY="$BUILD_DIR/spectral_cluster"
BASENAME=$(basename "$DATA" _X.npy)

echo "============================================"
echo " Profiling: $BASENAME, k=$K"
echo "============================================"

# ---- Nsight Systems: timeline overview ----
echo ""
echo "--- Nsight Systems (timeline) ---"
for PREC in fp64 fp32 fp16; do
    echo "  Precision: $PREC"
    nsys profile \
        --output "$PROFILE_DIR/${BASENAME}_${PREC}" \
        --force-overwrite true \
        --trace cuda,nvtx,osrt \
        "$BINARY" --data "$DATA" --k "$K" --precision "$PREC" --refine 2 \
        --output /dev/null \
        2>&1 | tail -3
done

# ---- Nsight Compute: kernel-level analysis ----
echo ""
echo "--- Nsight Compute (kernel analysis) ---"
echo "  Running FP32 with detailed metrics..."
ncu \
    --set full \
    --output "$PROFILE_DIR/${BASENAME}_fp32_kernels" \
    --force-overwrite \
    "$BINARY" --data "$DATA" --k "$K" --precision fp32 --refine 0 \
    --output /dev/null \
    2>&1 | tail -5

echo ""
echo "  Running FP64 baseline..."
ncu \
    --set full \
    --output "$PROFILE_DIR/${BASENAME}_fp64_kernels" \
    --force-overwrite \
    "$BINARY" --data "$DATA" --k "$K" --precision fp64 --refine 0 \
    --output /dev/null \
    2>&1 | tail -5

echo ""
echo "============================================"
echo " Profiles saved to $PROFILE_DIR/"
echo " Open with: nsys-ui / ncu-ui"
echo "============================================"
