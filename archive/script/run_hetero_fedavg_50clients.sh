#!/bin/bash

# Heterogeneous FedAvg Training Script for 50 Clients
# Created: $(date)
# Description: Runs Heterogeneous FedAvg algorithm on federated_partition_shared_50clients dataset

set -e

source /home/zzz0054/geo-trax/yolo_inference_env/bin/activate
export CUDA_VISIBLE_DEVICES=6

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINES_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ALGORITHM_DIR="${BASELINES_DIR}/algorithms"
FEDERATED_DATA_DIR="/home/zzz0054/box_videos/federated_partition_shared_50clients"
WEIGHTS_PATH="/home/zzz0054/geo-trax/models/yolo11l.pt"
# Generate timestamp for unique run identification
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
PROJECT_DIR="${BASELINES_DIR}/results/runs_hetero_fedavg_50clients_${TIMESTAMP}"
METRICS_FILE="${PROJECT_DIR}/hetero_fedavg_50clients_metrics_${TIMESTAMP}.csv"

# Training Parameters (same as FedAvg/FedProx)
ROUNDS=10
LOCAL_EPOCHS=5
BATCH_SIZE=12
IMAGE_SIZE=640
DEVICE="0"
CACHE="disk"
SEED=42

# Heterogeneous FL Parameters
ELASTIC_RATIO=0.6           # 60% of clients use elastic models
TARGET_REDUCTION=0.3        # 30% parameter reduction for elastic models
FINGERPRINT_DIM=256         # Fingerprint dimension for alignment
LAMBDA_FP=0.1              # Fingerprint regularization weight

# Print configuration
echo "=========================================="
echo "Heterogeneous FedAvg Training Configuration (50 Clients)"
echo "=========================================="
echo "Data Directory: ${FEDERATED_DATA_DIR}"
echo "Weights: ${WEIGHTS_PATH}"
echo "Project Dir: ${PROJECT_DIR}"
echo "Rounds: ${ROUNDS}"
echo "Local Epochs: ${LOCAL_EPOCHS}"
echo "Batch Size: ${BATCH_SIZE}"
echo "Elastic Ratio: ${ELASTIC_RATIO}"
echo "Target Reduction: ${TARGET_REDUCTION}%"
echo "Fingerprint Dimension: ${FINGERPRINT_DIM}"
echo "Lambda FP: ${LAMBDA_FP}"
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

if [ ! -f "${ALGORITHM_DIR}/hetero_fedavg.py" ]; then
    echo "Error: Heterogeneous FedAvg script not found: ${ALGORITHM_DIR}/hetero_fedavg.py"
    exit 1
fi

# Create output directory
mkdir -p "${PROJECT_DIR}"

# Change to algorithms directory
cd "${ALGORITHM_DIR}"

# Run Heterogeneous FedAvg training
echo "Starting Heterogeneous FedAvg training..."

python hetero_fedavg.py \
    --federated-clients-dir "${FEDERATED_DATA_DIR}" \
    --weights "${WEIGHTS_PATH}" \
    --clients 50 \
    --rounds ${ROUNDS} \
    --local-epochs ${LOCAL_EPOCHS} \
    --batch ${BATCH_SIZE} \
    --imgsz ${IMAGE_SIZE} \
    --device "${DEVICE}" \
    --cache "${CACHE}" \
    --seed ${SEED} \
    --project "${PROJECT_DIR}" \
    --metrics-file "${METRICS_FILE}" \
    --eval-batch 4 \
    --elastic-ratio ${ELASTIC_RATIO} \
    --target-reduction ${TARGET_REDUCTION} \
    --fingerprint-dim ${FINGERPRINT_DIM} \
    --lambda-fp ${LAMBDA_FP}

echo "=========================================="
echo "Heterogeneous FedAvg Training Completed!"
echo "Results saved to: ${PROJECT_DIR}"
echo "Metrics saved to: ${METRICS_FILE}"
echo "=========================================="

# Display results
if [ -f "${METRICS_FILE}" ]; then
    echo "✅ Metrics CSV file generated successfully!"
    echo "Final Round Metrics:"
    tail -n 1 "${METRICS_FILE}" | cut -d',' -f1,6,7,8,9 | sed 's/,/ | /g'
else
    echo "❌ Metrics CSV file was NOT generated!"
    echo "Check for errors above."
fi