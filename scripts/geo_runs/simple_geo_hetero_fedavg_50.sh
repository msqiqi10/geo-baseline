#!/bin/bash

set -euo pipefail

# Simple Heterogeneous FedAvg smoke test for geo dataset (50 clients)
# Usage: bash scripts/geo_runs/simple_geo_hetero_fedavg_50.sh [GPU_ID]
# Default GPU_ID=1 (GPU 3 is disallowed)

GPU_ID="${1:-1}"
if [[ "$GPU_ID" == "3" ]]; then
    echo "GPU 3 is disallowed. Pick another GPU." >&2
    exit 1
fi

FEDERATED_DIR="/home/zzz0054/geo_dataset/data/federated_50clients"
WEIGHTS="/home/zzz0054/geo-trax/models/yolo11l.pt"

# Activate venv explicitly per user rule
source ../yolo_inference_env/bin/activate

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
TS="$(date +%Y%m%d_%H%M%S)"
PROJECT_DIR="/home/zzz0054/geo-trax/baselines/results/runs_hetero_geo50_${TS}"
METRICS_FILE="${PROJECT_DIR}/hetero_geo50_metrics_${TS}.csv"
LOG_FILE="/home/zzz0054/geo-trax/baselines/logs/hetero_geo50_${TS}.log"

mkdir -p "${PROJECT_DIR}" /home/zzz0054/geo-trax/baselines/logs

echo "=========================================="
echo "Simple Hetero FedAvg Test (50 clients)"
echo "=========================================="
echo "GPU: ${GPU_ID}"
echo "Federated Dir: ${FEDERATED_DIR}"
echo "Weights: ${WEIGHTS}"
echo "Project Dir: ${PROJECT_DIR}"
echo "Metrics File: ${METRICS_FILE}"
echo "=========================================="

python algorithms/hetero_fedavg.py \
  --federated-clients-dir "${FEDERATED_DIR}" \
  --weights "${WEIGHTS}" \
  --rounds 1 \
  --local-epochs 1 \
  --batch 12 \
  --imgsz 640 \
  --device 0 \
  --cache disk \
  --seed 42 \
  --project "${PROJECT_DIR}" \
  --metrics-file "${METRICS_FILE}" \
  --eval-batch 4 \
  --elastic-ratio 0.5 \
  --target-reduction 0.3 \
  --fingerprint-dim 256 \
  --lambda-fp 0.1 | tee "${LOG_FILE}"


