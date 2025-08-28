#!/bin/bash

# FedAvg Training Script
# Usage: bash run_fedavg_50clients.sh [DATASET_NAME]
# Example: bash run_fedavg_50clients.sh box_videos_50

set -e  # Exit on any error

source /home/zzz0054/geo-trax/yolo_inference_env/bin/activate
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-7}

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINES_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ALGORITHM_DIR="${BASELINES_DIR}/algorithms"

# Load dataset configurations
source "${SCRIPT_DIR}/dataset_configs.sh"

# Get dataset from parameter or default
DATASET_NAME="${1:-box_videos_50}"
CLIENT_COUNT=$(get_client_count "$DATASET_NAME")

# Validate and get dataset path
if ! validate_dataset "$DATASET_NAME"; then
    list_datasets
    exit 1
fi

FEDERATED_DATA_DIR=$(get_dataset_path "$DATASET_NAME")
WEIGHTS_PATH="/home/zzz0054/geo-trax/models/yolo11l.pt"
# Generate timestamp for unique run identification
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
PROJECT_DIR="${BASELINES_DIR}/results/runs_fedavg_${DATASET_NAME}_${TIMESTAMP}"
METRICS_FILE="${PROJECT_DIR}/fedavg_${DATASET_NAME}_metrics_${TIMESTAMP}.csv"

# Training Parameters
ROUNDS=10
LOCAL_EPOCHS=5
BATCH_SIZE=12
IMAGE_SIZE=640
DEVICE="auto"
CACHE="disk"
SEED=42

# Print configuration
echo "=========================================="
echo "FedAvg Training Configuration"
echo "=========================================="
echo "Dataset: ${DATASET_NAME} (${CLIENT_COUNT} clients)"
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

if [ ! -f "${ALGORITHM_DIR}/fedavg_refactored.py" ]; then
    echo "Error: FedAvg script not found: ${ALGORITHM_DIR}/fedavg_refactored.py"
    exit 1
fi

# Create output directory
mkdir -p "${PROJECT_DIR}"

# Change to algorithms directory (required for imports)
cd "${ALGORITHM_DIR}"

# Run FedAvg training
echo "Starting FedAvg training..."
echo "Command: python fedavg_refactored.py --federated-clients-dir ${FEDERATED_DATA_DIR} --weights ${WEIGHTS_PATH} --rounds ${ROUNDS} --local-epochs ${LOCAL_EPOCHS} --batch ${BATCH_SIZE} --imgsz ${IMAGE_SIZE} --device ${DEVICE} --cache ${CACHE} --seed ${SEED} --project ${PROJECT_DIR} --metrics-file ${METRICS_FILE}"

python fedavg_refactored.py \
    --federated-clients-dir "${FEDERATED_DATA_DIR}" \
    --weights "${WEIGHTS_PATH}" \
    --rounds ${ROUNDS} \
    --local-epochs ${LOCAL_EPOCHS} \
    --batch ${BATCH_SIZE} \
    --imgsz ${IMAGE_SIZE} \
    --device "${DEVICE}" \
    --cache "${CACHE}" \
    --seed ${SEED} \
    --project "${PROJECT_DIR}" \
    --metrics-file "${METRICS_FILE}" \
    --eval-batch 4

echo "=========================================="
echo "FedAvg Training Completed!"
echo "Results saved to: ${PROJECT_DIR}"
echo "Metrics saved to: ${METRICS_FILE}"
echo "=========================================="

# Display final metrics if available
if [ -f "${METRICS_FILE}" ]; then
    echo "Final Round Metrics:"
    tail -n 1 "${METRICS_FILE}" | cut -d',' -f1,6,7,8,9 | sed 's/,/ | /g'
fi