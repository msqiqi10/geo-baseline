#!/bin/bash

# Test Heterogeneous FedAvg with Toy Dataset (2 clients)

set -e

source /home/zzz0054/geo-trax/yolo_inference_env/bin/activate
export CUDA_VISIBLE_DEVICES=6

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ALGORITHM_DIR="${SCRIPT_DIR}/algorithms"
FEDERATED_DATA_DIR="${SCRIPT_DIR}/federated_toy_2clients"
WEIGHTS_PATH="/home/zzz0054/geo-trax/models/yolo11l.pt"

# Generate timestamp for unique run identification
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
PROJECT_DIR="${SCRIPT_DIR}/results/test_hetero_fedavg_2clients_${TIMESTAMP}"
METRICS_FILE="${PROJECT_DIR}/hetero_fedavg_2clients_metrics_${TIMESTAMP}.csv"

# Training Parameters (reduced for quick testing)
ROUNDS=2
LOCAL_EPOCHS=1
BATCH_SIZE=2
IMAGE_SIZE=640
DEVICE="0"
CACHE="ram"
SEED=42

# Heterogeneous FL Parameters
ELASTIC_RATIO=0.5           # 50% elastic clients (1 out of 2)
TARGET_REDUCTION=0.3        # 30% parameter reduction
FINGERPRINT_DIM=64          # Smaller fingerprint for faster processing
LAMBDA_FP=0.1

# Print configuration
echo "=========================================="
echo "Heterogeneous FedAvg Toy Dataset Test"
echo "=========================================="
echo "Data Directory: ${FEDERATED_DATA_DIR}"
echo "Weights: ${WEIGHTS_PATH}"
echo "Project Dir: ${PROJECT_DIR}"
echo "Rounds: ${ROUNDS}"
echo "Local Epochs: ${LOCAL_EPOCHS}"
echo "Clients: 2 (1 elastic, 1 full)"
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

# Change to algorithms directory
cd "${ALGORITHM_DIR}"

# Run Heterogeneous FedAvg training
echo "Starting Heterogeneous FedAvg toy test..."

python hetero_fedavg.py \
    --federated-clients-dir "${FEDERATED_DATA_DIR}" \
    --weights "${WEIGHTS_PATH}" \
    --clients 2 \
    --rounds ${ROUNDS} \
    --local-epochs ${LOCAL_EPOCHS} \
    --batch ${BATCH_SIZE} \
    --imgsz ${IMAGE_SIZE} \
    --device "${DEVICE}" \
    --cache "${CACHE}" \
    --seed ${SEED} \
    --project "${PROJECT_DIR}" \
    --metrics-file "${METRICS_FILE}" \
    --eval-batch 2 \
    --elastic-ratio ${ELASTIC_RATIO} \
    --target-reduction ${TARGET_REDUCTION} \
    --fingerprint-dim ${FINGERPRINT_DIM} \
    --lambda-fp ${LAMBDA_FP}

echo "=========================================="
echo "Heterogeneous FedAvg Toy Test Completed!"
echo "Results saved to: ${PROJECT_DIR}"
echo "Metrics saved to: ${METRICS_FILE}"
echo "=========================================="

# Display results
if [ -f "${METRICS_FILE}" ]; then
    echo "✅ Metrics CSV file generated successfully!"
    echo "CSV contents:"
    cat "${METRICS_FILE}"
else
    echo "❌ Metrics CSV file was NOT generated!"
    echo "Check for errors above."
fi