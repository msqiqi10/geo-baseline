#!/bin/bash

set -euo pipefail

# Launcher for 4 new baseline algorithms: FedMRL, FedProto, FIARSE, FedGen
# Runs across 3 datasets on GPUs 0,1,2,4 (avoiding GPU 3)

source /home/zzz0054/geo-trax/yolo_inference_env/bin/activate

WEIGHTS="/home/zzz0054/geo-trax/models/yolo11l.pt"
EXPERIMENTS_BASE="/home/zzz0054/geo-trax/experiments"
LOG_DIR="${EXPERIMENTS_BASE}/logs"
mkdir -p "${LOG_DIR}"

# Datasets
DATASETS=(
  "/home/zzz0054/geo_dataset/data/federated_10clients"
  "/home/zzz0054/geo_dataset/data/federated_50clients"
  "/home/zzz0054/box_videos/federated_partition_shared_50clients_corrected"
)

# Common params 
ROUNDS=10
LOCAL_EPOCHS=5
BATCH_SIZE=12
IMAGE_SIZE=640
CACHE="disk"
SEED=42
EVAL_BATCH=4

# GPU assignments for new algorithms (avoiding GPU 3)
declare -A ALGO_GPU_MAP=(
  ["fedmrl"]="0"
  ["fedproto"]="1" 
  ["fiarse"]="2"
  ["fedgen"]="4"
)

run_algorithm() {
  local algo="$1"
  local dataset_dir="$2"
  local gpu_id="${ALGO_GPU_MAP[$algo]}"
  
  local dataset_name ts project_dir metrics_file log_file
  dataset_name="$(basename "${dataset_dir}")"
  ts="$(date +%Y%m%d_%H%M%S)"
  project_dir="${EXPERIMENTS_BASE}/${algo}_${dataset_name}_${ts}"
  metrics_file="${project_dir}/${algo}_${dataset_name}_metrics_${ts}.csv"
  log_file="${LOG_DIR}/${algo}_${dataset_name}_${ts}.log"
  mkdir -p "${project_dir}" "${LOG_DIR}"

  echo "=========================================="
  echo "Launching ${algo} on ${dataset_dir} (GPU ${gpu_id})"
  echo "Project: ${project_dir}"
  echo "Log: ${log_file}"
  echo "=========================================="

  python "/home/zzz0054/geo-trax/baselines/algorithms/${algo}_refactored.py" \
    --federated-clients-dir "${dataset_dir}" \
    --weights "${WEIGHTS}" \
    --rounds ${ROUNDS} \
    --local-epochs ${LOCAL_EPOCHS} \
    --batch ${BATCH_SIZE} \
    --imgsz ${IMAGE_SIZE} \
    --device ${gpu_id} \
    --tmp "/home/zzz0054/geo-trax/baselines/tmp_gpu${gpu_id}" \
    --cache "${CACHE}" \
    --seed ${SEED} \
    --project "${project_dir}" \
    --metrics-file "${metrics_file}" \
    --eval-batch ${EVAL_BATCH} | tee "${log_file}"
}

# Function to run algorithm on specific GPU in background
run_algo_background() {
  local algo="$1"
  echo "Starting ${algo} jobs in background on GPU ${ALGO_GPU_MAP[$algo]}..."
  
  (
    for dataset_dir in "${DATASETS[@]}"; do
      run_algorithm "${algo}" "${dataset_dir}"
    done
  ) &
}

# Launch all algorithms in parallel on different GPUs
echo "=========================================="
echo "Launching 4 new baseline algorithms in parallel"
echo "FedMRL -> GPU 0"
echo "FedProto -> GPU 1" 
echo "FIARSE -> GPU 2"
echo "FedGen -> GPU 4"
echo "=========================================="

run_algo_background "fedmrl"
run_algo_background "fedproto"  
run_algo_background "fiarse"
run_algo_background "fedgen"

# Wait for all background jobs to complete
wait

echo "=========================================="
echo "All new baseline algorithms completed!"
echo "Results saved to: ${EXPERIMENTS_BASE}/"
echo "Logs saved to: ${LOG_DIR}/"
echo "=========================================="