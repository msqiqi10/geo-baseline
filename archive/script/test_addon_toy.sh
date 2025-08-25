#!/bin/bash

# Test Addon Algorithms on Toy Dataset
# Tests: Hierarchical3D, HyperFLAW, FedSTO

set -e

source /home/zzz0054/geo-trax/yolo_inference_env/bin/activate
export CUDA_VISIBLE_DEVICES=0

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINES_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ALGORITHM_DIR="${BASELINES_DIR}/algorithms"
FEDERATED_DATA_DIR="/home/zzz0054/geo-trax/baselines/federated_toy_2clients"  # TOY DATASET
WEIGHTS_PATH="/home/zzz0054/geo-trax/models/yolo11l.pt"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
PROJECT_DIR="${BASELINES_DIR}/results/runs_addon_toy_${TIMESTAMP}"

# Training Parameters (minimal for toy testing)
ROUNDS=2
LOCAL_EPOCHS=1
BATCH_SIZE=4
DEVICE="auto"
CACHE="ram"

echo "=========================================="
echo "Addon Algorithms Toy Dataset Test"
echo "=========================================="
echo "Data Directory: ${FEDERATED_DATA_DIR}"
echo "Weights: ${WEIGHTS_PATH}"
echo "Project Dir: ${PROJECT_DIR}"
echo "Rounds: ${ROUNDS}"
echo "Local Epochs: ${LOCAL_EPOCHS}"
echo "Batch Size: ${BATCH_SIZE}"
echo "=========================================="

# Check dependencies
if [ ! -d "${FEDERATED_DATA_DIR}" ]; then
    echo "Error: Toy federated data directory not found: ${FEDERATED_DATA_DIR}"
    exit 1
fi

if [ ! -f "${WEIGHTS_PATH}" ]; then
    echo "Error: Weights file not found: ${WEIGHTS_PATH}"
    exit 1
fi

# Create output directory
mkdir -p "${PROJECT_DIR}"
cd "${ALGORITHM_DIR}"

# Test 1: Hierarchical 3D FedAvg
echo "🌐 Testing Hierarchical 3D FedAvg on toy dataset..."
python hierarchical3d_fedavg.py \
    --federated-clients-dir "${FEDERATED_DATA_DIR}" \
    --weights "${WEIGHTS_PATH}" \
    --rounds ${ROUNDS} \
    --local-epochs ${LOCAL_EPOCHS} \
    --batch ${BATCH_SIZE} \
    --device "${DEVICE}" \
    --cache "${CACHE}" \
    --project "${PROJECT_DIR}" \
    --metrics-file "${PROJECT_DIR}/hierarchical3d_toy_metrics.csv" \
    --hierarchy-levels 2 \
    # --save-models  # Commented out to save space

echo "✅ Hierarchical 3D FedAvg test completed!"

# Test 2: HyperFLAW
echo "🌦️ Testing HyperFLAW on toy dataset..."
python hyperflaw_fedavg.py \
    --federated-clients-dir "${FEDERATED_DATA_DIR}" \
    --weights "${WEIGHTS_PATH}" \
    --rounds ${ROUNDS} \
    --local-epochs ${LOCAL_EPOCHS} \
    --batch ${BATCH_SIZE} \
    --device "${DEVICE}" \
    --cache "${CACHE}" \
    --project "${PROJECT_DIR}" \
    --metrics-file "${PROJECT_DIR}/hyperflaw_toy_metrics.csv" \
    --weather-conditions clear rain \
    # --save-models  # Commented out to save space

echo "✅ HyperFLAW test completed!"

# Test 3: FedSTO
echo "🎯 Testing FedSTO on toy dataset..."
python fedsto.py \
    --federated-clients-dir "${FEDERATED_DATA_DIR}" \
    --weights "${WEIGHTS_PATH}" \
    --rounds 2 \
    --local-epochs ${LOCAL_EPOCHS} \
    --batch ${BATCH_SIZE} \
    --device "${DEVICE}" \
    --cache "${CACHE}" \
    --project "${PROJECT_DIR}" \
    --metrics-file "${PROJECT_DIR}/fedsto_toy_metrics.csv" \
    --stage1-rounds 1 \
    --orthogonal-weight 0.01 \
    # --save-models  # Commented out to save space

echo "✅ FedSTO test completed!"

echo "=========================================="
echo "All Addon Algorithms Toy Tests Completed!"
echo "Results saved to: ${PROJECT_DIR}"
echo "=========================================="

# Check results
echo ""
echo "📊 Generated Results:"
ls -la "${PROJECT_DIR}"/*.csv 2>/dev/null || echo "No CSV files found"

echo ""
echo "🔍 Quick results check:"
if [ -f "${PROJECT_DIR}/hierarchical3d_toy_metrics.csv" ]; then
    echo "✅ Hierarchical 3D metrics generated"
    tail -2 "${PROJECT_DIR}/hierarchical3d_toy_metrics.csv" | head -1
else
    echo "❌ Hierarchical 3D metrics missing"
fi

if [ -f "${PROJECT_DIR}/hyperflaw_toy_metrics.csv" ]; then
    echo "✅ HyperFLAW metrics generated"  
    tail -2 "${PROJECT_DIR}/hyperflaw_toy_metrics.csv" | head -1
else
    echo "❌ HyperFLAW metrics missing"
fi

if [ -f "${PROJECT_DIR}/fedsto_toy_metrics.csv" ]; then
    echo "✅ FedSTO metrics generated"
    tail -2 "${PROJECT_DIR}/fedsto_toy_metrics.csv" | head -1
else
    echo "❌ FedSTO metrics missing"
fi