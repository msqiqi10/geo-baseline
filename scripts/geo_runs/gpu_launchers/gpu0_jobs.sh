#!/bin/bash

set -euo pipefail

# Per-GPU job launcher (GPU 0). Runs FedAvg, FedProx, Hetero-FedAvg across 3 datasets.
# Outputs go to /home/zzz0054/geo-trax/experiments (not results/).

# Activate venv explicitly per user rule
source /home/zzz0054/geo-trax/yolo_inference_env/bin/activate

GPU_ID=0
if [[ "$GPU_ID" == "3" ]]; then
    echo "GPU 3 is disallowed. Pick another GPU." >&2
    exit 1
fi

WEIGHTS="/home/zzz0054/geo-trax/models/yolo11l_gpu0.pt"
EXPERIMENTS_BASE="/home/zzz0054/geo-trax/experiments"
LOG_DIR="${EXPERIMENTS_BASE}/logs"
mkdir -p "${LOG_DIR}"

# Datasets
DATASETS=(
  "/home/zzz0054/geo_dataset/data/federated_10clients"
  "/home/zzz0054/geo_dataset/data/federated_50clients"
  "/home/zzz0054/box_videos/federated_partition_shared_50clients_corrected"
)

# Common params (from run_fedavg_10clients.sh)
ROUNDS=10
LOCAL_EPOCHS=5
BATCH_SIZE=12
IMAGE_SIZE=640
DEVICE="${GPU_ID}"
CACHE="disk"
SEED=42
EVAL_BATCH=4

# Hetero-FedAvg params (from run_hetero_fedavg_10clients.sh)
ELASTIC_RATIO=0.5
TARGET_REDUCTION=0.3
FINGERPRINT_DIM=256
LAMBDA_FP=0.1

run_job() {
  local algo="$1"; shift
  local dataset_dir="$1"; shift
  local dataset_name ts project_dir metrics_file log_file
  dataset_name="$(basename "${dataset_dir}")"
  ts="$(date +%Y%m%d_%H%M%S)"
  project_dir="${EXPERIMENTS_BASE}/${algo}_${dataset_name}_${ts}"
  metrics_file="${project_dir}/${algo}_${dataset_name}_metrics_${ts}.csv"
  log_file="${LOG_DIR}/${algo}_${dataset_name}_${ts}.log"
  mkdir -p "${project_dir}" "${LOG_DIR}"

  echo "=========================================="
  echo "Launching ${algo} on ${dataset_dir} (GPU ${GPU_ID})"
  echo "Project: ${project_dir}"
  echo "Log: ${log_file}"
  echo "=========================================="

  if [[ "${algo}" == "fedavg" ]]; then
    python /home/zzz0054/geo-trax/baselines/algorithms/fedavg_refactored.py \
      --federated-clients-dir "${dataset_dir}" \
      --weights "${WEIGHTS}" \
      --rounds ${ROUNDS} \
      --local-epochs ${LOCAL_EPOCHS} \
      --batch ${BATCH_SIZE} \
      --imgsz ${IMAGE_SIZE} \
      --device ${DEVICE} --tmp /home/zzz0054/geo-trax/baselines/tmp_gpu0 \
      --cache "${CACHE}" \
      --seed ${SEED} \
      --project "${project_dir}" \
      --metrics-file "${metrics_file}" \
      --eval-batch ${EVAL_BATCH} | tee "${log_file}"
  elif [[ "${algo}" == "fedprox" ]]; then
    python /home/zzz0054/geo-trax/baselines/algorithms/fedprox_refactored.py \
      --federated-clients-dir "${dataset_dir}" \
      --weights "${WEIGHTS}" \
      --rounds ${ROUNDS} \
      --local-epochs ${LOCAL_EPOCHS} \
      --batch ${BATCH_SIZE} \
      --imgsz ${IMAGE_SIZE} \
      --device ${DEVICE} --tmp /home/zzz0054/geo-trax/baselines/tmp_gpu0 \
      --cache "${CACHE}" \
      --seed ${SEED} \
      --project "${project_dir}" \
      --metrics-file "${metrics_file}" \
      --eval-batch ${EVAL_BATCH} \
      --mu 0.01 | tee "${log_file}"
  elif [[ "${algo}" == "hetero_fedavg" ]]; then
    python /home/zzz0054/geo-trax/baselines/algorithms/hetero_fedavg.py \
      --federated-clients-dir "${dataset_dir}" \
      --weights "${WEIGHTS}" \
      --rounds ${ROUNDS} \
      --local-epochs ${LOCAL_EPOCHS} \
      --batch ${BATCH_SIZE} \
      --imgsz ${IMAGE_SIZE} \
      --device ${DEVICE} --tmp /home/zzz0054/geo-trax/baselines/tmp_gpu0 \
      --cache "${CACHE}" \
      --seed ${SEED} \
      --project "${project_dir}" \
      --metrics-file "${metrics_file}" \
      --eval-batch ${EVAL_BATCH} \
      --elastic-ratio ${ELASTIC_RATIO} \
      --target-reduction ${TARGET_REDUCTION} \
      --fingerprint-dim ${FINGERPRINT_DIM} \
      --lambda-fp ${LAMBDA_FP} | tee "${log_file}"
  else
    echo "Unknown algorithm: ${algo}" >&2; return 1
  fi
}

for d in "${DATASETS[@]}"; do
  run_job fedavg "${d}"
  run_job fedprox "${d}"
  run_job hetero_fedavg "${d}"
done


