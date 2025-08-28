#!/bin/bash

set -euo pipefail

# HyperFLAW-FedAvg launcher on GPU 5 running 3 datasets sequentially

source /home/zzz0054/geo-trax/yolo_inference_env/bin/activate

GPU_ID=5
if [[ "$GPU_ID" == "3" ]]; then
    echo "GPU 3 is disallowed. Pick another GPU." >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

WEIGHTS="/home/zzz0054/geo-trax/models/yolo11l.pt"
EXPERIMENTS_BASE="/home/zzz0054/geo-trax/experiments"
LOG_DIR="${EXPERIMENTS_BASE}/logs"
mkdir -p "${LOG_DIR}"

DATASETS=(
  "/home/zzz0054/geo_dataset/data/federated_10clients"
  "/home/zzz0054/geo_dataset/data/federated_50clients"
  "/home/zzz0054/box_videos/federated_partition_shared_50clients_corrected"
)

ROUNDS=10
LOCAL_EPOCHS=5
BATCH_SIZE=12
IMAGE_SIZE=640
DEVICE="0"
CACHE="disk"
SEED=42
EVAL_BATCH=4

WEATHER_CONDITIONS=(clear rain)

for dataset_dir in "${DATASETS[@]}"; do
  dataset_name="$(basename "${dataset_dir}")"
  ts="$(date +%Y%m%d_%H%M%S)"
  project_dir="${EXPERIMENTS_BASE}/hyperflaw_fedavg_${dataset_name}_${ts}"
  metrics_file="${project_dir}/hyperflaw_fedavg_${dataset_name}_metrics_${ts}.csv"
  log_file="${LOG_DIR}/hyperflaw_fedavg_${dataset_name}_${ts}.log"
  mkdir -p "${project_dir}" "${LOG_DIR}"

  echo "==== HyperFLAW-FedAvg on ${dataset_dir} (GPU ${GPU_ID}) ===="
  python /home/zzz0054/geo-trax/baselines/algorithms/hyperflaw_fedavg.py \
    --federated-clients-dir "${dataset_dir}" \
    --weights "${WEIGHTS}" \
    --rounds ${ROUNDS} \
    --local-epochs ${LOCAL_EPOCHS} \
    --batch ${BATCH_SIZE} \
    --imgsz ${IMAGE_SIZE} \
    --device ${DEVICE} \
    --cache "${CACHE}" \
    --seed ${SEED} \
    --project "${project_dir}" \
    --metrics-file "${metrics_file}" \
    --eval-batch ${EVAL_BATCH} \
    --weather-conditions "${WEATHER_CONDITIONS[@]}" | tee "${log_file}"
done



