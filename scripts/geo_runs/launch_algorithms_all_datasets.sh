#!/bin/bash

set -euo pipefail

# Launch FedAvg, FedProx, and Hetero-FedAvg across three datasets, one job per GPU (excluding GPU 3).
# Results and logs are stored under /home/zzz0054/geo-trax/experiments, NOT under results/.
#
# Usage:
#   bash scripts/geo_runs/launch_algorithms_all_datasets.sh

# Activate venv explicitly per user rule
source ../yolo_inference_env/bin/activate

# GPUs to use (skip GPU 3)
GPU_LIST=(0 1 2 4 5 6 7)

# Datasets (client_*/data.yaml layout)
DATASETS=(
  "/home/zzz0054/geo_dataset/data/federated_10clients"
  "/home/zzz0054/geo_dataset/data/federated_50clients"
  "/home/zzz0054/box_videos/federated_partition_shared_50clients_corrected"
)

# Algorithms to run
ALGORITHMS=("fedavg" "fedprox" "hetero_fedavg")

# Common parameters (referenced from run_fedavg_10clients.sh)
WEIGHTS="/home/zzz0054/geo-trax/models/yolo11l.pt"
ROUNDS=10
LOCAL_EPOCHS=5
BATCH_SIZE=12
IMAGE_SIZE=640
DEVICE="0"         # maps to the visible device index under CUDA_VISIBLE_DEVICES
CACHE="disk"
SEED=42
EVAL_BATCH=4

# Hetero-FedAvg parameters (referenced from run_hetero_fedavg_10clients.sh)
ELASTIC_RATIO=0.5
TARGET_REDUCTION=0.3
FINGERPRINT_DIM=256
LAMBDA_FP=0.1

# Output base (NOT under results/)
EXPERIMENTS_BASE="/home/zzz0054/geo-trax/experiments"
LOG_DIR="${EXPERIMENTS_BASE}/logs"
mkdir -p "${LOG_DIR}"

gpu_idx=0

launch_job() {
  local algo="$1"
  local dataset_dir="$2"
  local gpu_id="$3"

  local dataset_name
  dataset_name="$(basename "${dataset_dir}")"
  local ts
  ts="$(date +%Y%m%d_%H%M%S)"

  local project_dir
  project_dir="${EXPERIMENTS_BASE}/${algo}_${dataset_name}_${ts}"
  local metrics_file
  metrics_file="${project_dir}/${algo}_${dataset_name}_metrics_${ts}.csv"
  local log_file
  log_file="${LOG_DIR}/${algo}_${dataset_name}_${ts}.log"

  mkdir -p "${project_dir}" "${LOG_DIR}"

  local session
  session="${algo}_${dataset_name}_g${gpu_id}"

  # Build algorithm-specific command
  local cmd
  if [[ "${algo}" == "fedavg" ]]; then
    cmd="python algorithms/fedavg_refactored.py \
      --federated-clients-dir \"${dataset_dir}\" \
      --weights \"${WEIGHTS}\" \
      --rounds ${ROUNDS} \
      --local-epochs ${LOCAL_EPOCHS} \
      --batch ${BATCH_SIZE} \
      --imgsz ${IMAGE_SIZE} \
      --device ${DEVICE} \
      --cache \"${CACHE}\" \
      --seed ${SEED} \
      --project \"${project_dir}\" \
      --metrics-file \"${metrics_file}\" \
      --eval-batch ${EVAL_BATCH}"
  elif [[ "${algo}" == "fedprox" ]]; then
    cmd="python algorithms/fedprox_refactored.py \
      --federated-clients-dir \"${dataset_dir}\" \
      --weights \"${WEIGHTS}\" \
      --rounds ${ROUNDS} \
      --local-epochs ${LOCAL_EPOCHS} \
      --batch ${BATCH_SIZE} \
      --imgsz ${IMAGE_SIZE} \
      --device ${DEVICE} \
      --cache \"${CACHE}\" \
      --seed ${SEED} \
      --project \"${project_dir}\" \
      --metrics-file \"${metrics_file}\" \
      --eval-batch ${EVAL_BATCH} \
      --mu 0.01"
  elif [[ "${algo}" == "hetero_fedavg" ]]; then
    cmd="python algorithms/hetero_fedavg.py \
      --federated-clients-dir \"${dataset_dir}\" \
      --weights \"${WEIGHTS}\" \
      --rounds ${ROUNDS} \
      --local-epochs ${LOCAL_EPOCHS} \
      --batch ${BATCH_SIZE} \
      --imgsz ${IMAGE_SIZE} \
      --device ${DEVICE} \
      --cache \"${CACHE}\" \
      --seed ${SEED} \
      --project \"${project_dir}\" \
      --metrics-file \"${metrics_file}\" \
      --eval-batch ${EVAL_BATCH} \
      --elastic-ratio ${ELASTIC_RATIO} \
      --target-reduction ${TARGET_REDUCTION} \
      --fingerprint-dim ${FINGERPRINT_DIM} \
      --lambda-fp ${LAMBDA_FP}"
  else
    echo "Unknown algorithm: ${algo}" >&2
    return 1
  fi

  # Create tmux session and run
  tmux new-session -d -s "${session}"
  tmux send-keys -t "${session}" "source ../yolo_inference_env/bin/activate" C-m
  tmux send-keys -t "${session}" "export CUDA_VISIBLE_DEVICES=${gpu_id}" C-m
  tmux send-keys -t "${session}" "echo Running ${algo} on ${dataset_name} using GPU ${gpu_id}" C-m
  tmux send-keys -t "${session}" "${cmd} | tee \"${log_file}\"" C-m

  echo "Launched session: ${session} (GPU ${gpu_id}) -> log: ${log_file}"
}

for dataset in "${DATASETS[@]}"; do
  for algo in "${ALGORITHMS[@]}"; do
    gpu="${GPU_LIST[$((gpu_idx % ${#GPU_LIST[@]}))]}"
    launch_job "${algo}" "${dataset}" "${gpu}"
    gpu_idx=$((gpu_idx + 1))
    sleep 1
  done
done

echo "All jobs launched. Use 'tmux ls' to list sessions and 'tmux attach -t <session>' to view logs."


