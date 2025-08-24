#!/bin/bash

# FedProx Training Script for 25 Clients
# Created: $(date)
# Description: Runs FedProx algorithm on federated_partition_shared_25clients dataset

set -e  # Exit on any error

source /home/zzz0054/geo-trax/yolo_inference_env/bin/activate
export CUDA_VISIBLE_DEVICES=5

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINES_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ALGORITHM_DIR="${BASELINES_DIR}/algorithms"
FEDERATED_DATA_DIR="/home/zzz0054/box_videos/federated_partition_shared_25clients"
WEIGHTS_PATH="/home/zzz0054/geo-trax/models/yolo11l.pt"
# Generate timestamp for unique run identification
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
PROJECT_DIR="${BASELINES_DIR}/results/runs_fedprox_25clients_${TIMESTAMP}"
METRICS_FILE="${PROJECT_DIR}/fedprox_25clients_metrics_${TIMESTAMP}.csv"

# Training Parameters (same as 10 clients)
ROUNDS=10
LOCAL_EPOCHS=5
BATCH_SIZE=12
IMAGE_SIZE=640
DEVICE="auto"
CACHE="disk"
SEED=42
MU=0.01  # FedProx proximal coefficient

# Print configuration
echo "=========================================="
echo "FedProx Training Configuration (25 Clients)"
echo "=========================================="
echo "Data Directory: ${FEDERATED_DATA_DIR}"
echo "Weights: ${WEIGHTS_PATH}"
echo "Project Dir: ${PROJECT_DIR}"
echo "Rounds: ${ROUNDS}"
echo "Local Epochs: ${LOCAL_EPOCHS}"
echo "Batch Size: ${BATCH_SIZE}"
echo "Image Size: ${IMAGE_SIZE}"
echo "Device: ${DEVICE}"
echo "Cache: ${CACHE}"
echo "Seed: ${SEED}"
echo "Mu (FedProx): ${MU}"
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

if [ ! -f "${ALGORITHM_DIR}/fedprox_refactored.py" ]; then
    echo "Error: FedProx script not found: ${ALGORITHM_DIR}/fedprox_refactored.py"
    exit 1
fi

# Create output directory
mkdir -p "${PROJECT_DIR}"

# Change to algorithms directory (required for imports)
cd "${ALGORITHM_DIR}"

# Run FedProx training
echo "Starting FedProx training..."
echo "Command: python fedprox_refactored.py --federated-clients-dir ${FEDERATED_DATA_DIR} --weights ${WEIGHTS_PATH} --clients 25 --rounds ${ROUNDS} --local-epochs ${LOCAL_EPOCHS} --batch ${BATCH_SIZE} --imgsz ${IMAGE_SIZE} --device ${DEVICE} --cache ${CACHE} --seed ${SEED} --mu ${MU} --project ${PROJECT_DIR} --metrics-file ${METRICS_FILE}"

python fedprox_refactored.py \
    --federated-clients-dir "${FEDERATED_DATA_DIR}" \
    --weights "${WEIGHTS_PATH}" \
    --clients 25 \
    --rounds ${ROUNDS} \
    --local-epochs ${LOCAL_EPOCHS} \
    --batch ${BATCH_SIZE} \
    --imgsz ${IMAGE_SIZE} \
    --device "${DEVICE}" \
    --cache "${CACHE}" \
    --seed ${SEED} \
    --mu ${MU} \
    --project "${PROJECT_DIR}" \
    --metrics-file "${METRICS_FILE}" \
    --eval-batch 4

echo "=========================================="
echo "FedProx Training Completed!"
echo "Results saved to: ${PROJECT_DIR}"
echo "Metrics saved to: ${METRICS_FILE}"
echo "=========================================="

# Display final metrics if available
if [ -f "${METRICS_FILE}" ]; then
    echo "Final Round Metrics:"
    tail -n 1 "${METRICS_FILE}" | cut -d',' -f1,6,7,8,9 | sed 's/,/ | /g'
fi