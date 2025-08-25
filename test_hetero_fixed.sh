#!/bin/bash

# Test Heterogeneous FedAvg on Toy Dataset with Fixed Code
# Only 2 clients, minimal rounds to verify fixes

set -e

# Activate environment
source /home/zzz0054/geo-trax/yolo_inference_env/bin/activate
export CUDA_VISIBLE_DEVICES=0

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINES_DIR="${SCRIPT_DIR}"
ALGORITHM_DIR="${BASELINES_DIR}/algorithms"
FEDERATED_DATA_DIR="${BASELINES_DIR}/federated_toy_2clients"
WEIGHTS_PATH="/home/zzz0054/geo-trax/models/yolo11l.pt"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
PROJECT_DIR="${BASELINES_DIR}/results/test_hetero_fixed_${TIMESTAMP}"
METRICS_FILE="${PROJECT_DIR}/hetero_fixed_metrics_${TIMESTAMP}.csv"

# Minimal parameters for testing
ROUNDS=3
LOCAL_EPOCHS=2
BATCH_SIZE=4
IMAGE_SIZE=640
DEVICE="0"
CACHE="disk"
SEED=42

# Heterogeneous FL Parameters
ELASTIC_RATIO=0.5          # 50% of clients use elastic models
TARGET_REDUCTION=0.3       # 30% parameter reduction for elastic models
FINGERPRINT_DIM=64         # Smaller fingerprint for toy test
LAMBDA_FP=0.1              # Fingerprint regularization weight

echo "=========================================="
echo "Testing Fixed Heterogeneous FedAvg on Toy Dataset"
echo "=========================================="
echo "Data Directory: ${FEDERATED_DATA_DIR}"
echo "Project Dir: ${PROJECT_DIR}"
echo "Rounds: ${ROUNDS}"
echo "Local Epochs: ${LOCAL_EPOCHS}"
echo "Batch Size: ${BATCH_SIZE}"
echo "Clients: 2"
echo "=========================================="

# Create output directory
mkdir -p "${PROJECT_DIR}"

# Change to algorithms directory
cd "${ALGORITHM_DIR}"

# Run test with all output logged
echo "Starting test run..."
python hetero_fedavg.py \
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
    --eval-batch 2 \
    --elastic-ratio ${ELASTIC_RATIO} \
    --target-reduction ${TARGET_REDUCTION} \
    --fingerprint-dim ${FINGERPRINT_DIM} \
    --lambda-fp ${LAMBDA_FP} 2>&1 | tee "${PROJECT_DIR}/test_output.log"

echo "=========================================="
echo "Test completed!"
echo "Results: ${PROJECT_DIR}"
echo "Full log: ${PROJECT_DIR}/test_output.log"
echo "=========================================="

# Show any errors
if grep -i "error\|traceback\|exception" "${PROJECT_DIR}/test_output.log" > /dev/null; then
    echo "⚠️  Errors found in log:"
    grep -i -A 2 -B 1 "error\|traceback\|exception" "${PROJECT_DIR}/test_output.log" || true
else
    echo "✅ No errors detected"
fi