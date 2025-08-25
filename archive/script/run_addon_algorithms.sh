#!/bin/bash

# Addon Algorithms Demonstration Script
# Minimal reproductions of 3 federated learning papers

set -e

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINES_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ALGORITHM_DIR="${BASELINES_DIR}/algorithms"
FEDERATED_DATA_DIR="/home/zzz0054/box_videos/federated_partition_shared_10clients"
WEIGHTS_PATH="/home/zzz0054/geo-trax/models/yolo11l.pt"
PROJECT_DIR="${BASELINES_DIR}/results/runs_addon_algorithms"

# Training Parameters
ROUNDS=5
LOCAL_EPOCHS=2
BATCH_SIZE=8
DEVICE="auto"
CACHE="ram"

echo "=========================================="
echo "Addon Algorithms Demonstration"
echo "=========================================="
echo "Data Directory: ${FEDERATED_DATA_DIR}"
echo "Weights: ${WEIGHTS_PATH}"
echo "Project Dir: ${PROJECT_DIR}"
echo "Rounds: ${ROUNDS}"
echo "Local Epochs: ${LOCAL_EPOCHS}"
echo "=========================================="

# Check dependencies
if [ ! -d "${FEDERATED_DATA_DIR}" ]; then
    echo "Error: Federated data directory not found: ${FEDERATED_DATA_DIR}"
    exit 1
fi

if [ ! -f "${WEIGHTS_PATH}" ]; then
    echo "Error: Weights file not found: ${WEIGHTS_PATH}"
    exit 1
fi

# Create output directory
mkdir -p "${PROJECT_DIR}"
cd "${ALGORITHM_DIR}"

# Run Paper 1: Hierarchical 3D FedAvg
echo "🌐 Running Paper 1: Hierarchical 3D FedAvg..."
python hierarchical3d_fedavg.py \
    --federated-clients-dir "${FEDERATED_DATA_DIR}" \
    --weights "${WEIGHTS_PATH}" \
    --rounds ${ROUNDS} \
    --local-epochs ${LOCAL_EPOCHS} \
    --batch ${BATCH_SIZE} \
    --device "${DEVICE}" \
    --cache "${CACHE}" \
    --project "${PROJECT_DIR}" \
    --metrics-file "${PROJECT_DIR}/hierarchical3d_metrics.csv" \
    --hierarchy-levels 2

echo "✅ Hierarchical 3D FedAvg completed!"

# Run Paper 2: HyperFLAW
echo "🌦️ Running Paper 2: HyperFLAW (Weather-Aware)..."
python hyperflaw_fedavg.py \
    --federated-clients-dir "${FEDERATED_DATA_DIR}" \
    --weights "${WEIGHTS_PATH}" \
    --rounds ${ROUNDS} \
    --local-epochs ${LOCAL_EPOCHS} \
    --batch ${BATCH_SIZE} \
    --device "${DEVICE}" \
    --cache "${CACHE}" \
    --project "${PROJECT_DIR}" \
    --metrics-file "${PROJECT_DIR}/hyperflaw_metrics.csv" \
    --weather-conditions clear rain fog

echo "✅ HyperFLAW completed!"

# Run Paper 3: FedSTO (Two-stage)
echo "🎯 Running Paper 3: FedSTO (Two-Stage Selective Training)..."
python fedsto.py \
    --federated-clients-dir "${FEDERATED_DATA_DIR}" \
    --weights "${WEIGHTS_PATH}" \
    --rounds 6 \
    --local-epochs ${LOCAL_EPOCHS} \
    --batch ${BATCH_SIZE} \
    --device "${DEVICE}" \
    --cache "${CACHE}" \
    --project "${PROJECT_DIR}" \
    --metrics-file "${PROJECT_DIR}/fedsto_metrics.csv" \
    --stage1-rounds 3 \
    --orthogonal-weight 0.01

echo "✅ FedSTO completed!"

echo "=========================================="
echo "All Addon Algorithms Completed!"
echo "Results saved to: ${PROJECT_DIR}"
echo "=========================================="

# Display summary
echo "Algorithm Summary:"
echo "📊 Hierarchical 3D: Hierarchical aggregation with network selection"
echo "🌦️ HyperFLAW: Weather-aware BN + hyperbolic space alignment"
echo "🎯 FedSTO: Two-stage selective training + orthogonal regularization"