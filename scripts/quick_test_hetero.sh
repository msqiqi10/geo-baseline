#!/bin/bash

# Quick Test: Hetero-FedAvg on 25 and 50 clients
# Parameters: 1 round, 1 local epoch for fast testing

set -e

source /home/zzz0054/geo-trax/yolo_inference_env/bin/activate
export CUDA_VISIBLE_DEVICES=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINES_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ALGORITHM_DIR="${BASELINES_DIR}/algorithms"
WEIGHTS_PATH="/home/zzz0054/geo-trax/models/yolo11l.pt"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# Minimal parameters for quick testing
ROUNDS=1
LOCAL_EPOCHS=1
BATCH_SIZE=8
DEVICE="auto"
CACHE="ram"

echo "=========================================="
echo "Quick Hetero-FedAvg Test: 25 and 50 clients"
echo "Parameters: ${ROUNDS} rounds, ${LOCAL_EPOCHS} local epochs"
echo "=========================================="

cd "${ALGORITHM_DIR}"

# Test 1: Hetero-FedAvg 25 clients
echo "🧪 Testing Hetero-FedAvg with 25 clients..."
FEDERATED_DATA_DIR="/home/zzz0054/box_videos/federated_partition_shared_25clients"
PROJECT_DIR="${BASELINES_DIR}/results/runs_hetero_fedavg_25clients_quick_${TIMESTAMP}"

python hetero_fedavg.py \
    --federated-clients-dir "${FEDERATED_DATA_DIR}" \
    --weights "${WEIGHTS_PATH}" \
    --rounds ${ROUNDS} \
    --local-epochs ${LOCAL_EPOCHS} \
    --batch ${BATCH_SIZE} \
    --device "${DEVICE}" \
    --cache "${CACHE}" \
    --project "${PROJECT_DIR}" \
    --metrics-file "${PROJECT_DIR}/hetero_fedavg_25clients_quick_metrics_${TIMESTAMP}.csv" \
    --elastic-ratio 0.5

echo "✅ Hetero-FedAvg 25 clients completed!"
echo "CSV saved to: ${PROJECT_DIR}/hetero_fedavg_25clients_quick_metrics_${TIMESTAMP}.csv"

# Test 2: Hetero-FedAvg 50 clients
echo "🧪 Testing Hetero-FedAvg with 50 clients..."
FEDERATED_DATA_DIR="/home/zzz0054/box_videos/federated_partition_shared_50clients"
PROJECT_DIR="${BASELINES_DIR}/results/runs_hetero_fedavg_50clients_quick_${TIMESTAMP}"

python hetero_fedavg.py \
    --federated-clients-dir "${FEDERATED_DATA_DIR}" \
    --weights "${WEIGHTS_PATH}" \
    --rounds ${ROUNDS} \
    --local-epochs ${LOCAL_EPOCHS} \
    --batch ${BATCH_SIZE} \
    --device "${DEVICE}" \
    --cache "${CACHE}" \
    --project "${PROJECT_DIR}" \
    --metrics-file "${PROJECT_DIR}/hetero_fedavg_50clients_quick_metrics_${TIMESTAMP}.csv" \
    --elastic-ratio 0.5

echo "✅ Hetero-FedAvg 50 clients completed!"
echo "CSV saved to: ${PROJECT_DIR}/hetero_fedavg_50clients_quick_metrics_${TIMESTAMP}.csv"

echo "=========================================="
echo "Hetero-FedAvg Quick Tests Completed!"
echo "=========================================="