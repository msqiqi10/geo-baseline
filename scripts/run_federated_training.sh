#!/bin/bash

# Unified Federated Learning Training Driver
# Usage: bash run_federated_training.sh <ALGORITHM> <DATASET> [EXTRA_ARGS...]
# 
# Examples:
#   bash run_federated_training.sh fedavg box_videos_10
#   bash run_federated_training.sh hetero_fedavg geo_dataset_50
#   bash run_federated_training.sh fedprox box_videos_10

set -e

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Load dataset configurations
source "${SCRIPT_DIR}/dataset_configs.sh"

# Define algorithm-to-script mapping
declare -A ALGORITHM_SCRIPTS
ALGORITHM_SCRIPTS["fedavg"]="run_fedavg_10clients.sh"
ALGORITHM_SCRIPTS["fedavg_10"]="run_fedavg_10clients.sh"
ALGORITHM_SCRIPTS["fedavg_50"]="run_fedavg_50clients.sh"
ALGORITHM_SCRIPTS["hetero_fedavg"]="run_hetero_fedavg_10clients.sh"
ALGORITHM_SCRIPTS["fedprox"]="run_fedprox_10clients.sh"
ALGORITHM_SCRIPTS["fedsto"]="run_fedsto_10clients.sh"
ALGORITHM_SCRIPTS["hierarchical3d_fedavg"]="run_hierarchical3d_fedavg_10clients.sh"
ALGORITHM_SCRIPTS["hyperflaw_fedavg"]="run_hyperflaw_fedavg_10clients.sh"

# Usage function
show_usage() {
    echo "=========================================="
    echo "Federated Learning Training Driver"
    echo "=========================================="
    echo "Usage: bash run_federated_training.sh <ALGORITHM> <DATASET> [EXTRA_ARGS...]"
    echo ""
    echo "Available Algorithms:"
    for alg in "${!ALGORITHM_SCRIPTS[@]}"; do
        echo "  $alg -> ${ALGORITHM_SCRIPTS[$alg]}"
    done
    echo ""
    echo "Available Datasets:"
    list_datasets
    echo ""
    echo "Examples:"
    echo "  bash run_federated_training.sh fedavg box_videos_10"
    echo "  bash run_federated_training.sh hetero_fedavg geo_dataset_50"
    echo "  bash run_federated_training.sh fedprox box_videos_10"
    echo "=========================================="
}

# Check arguments
if [[ $# -lt 2 ]]; then
    echo "Error: Missing required arguments" >&2
    show_usage
    exit 1
fi

ALGORITHM="$1"
DATASET="$2"
shift 2  # Remove first two args, leaving extra args

# Validate algorithm
if [[ -z "${ALGORITHM_SCRIPTS[$ALGORITHM]}" ]]; then
    echo "Error: Unknown algorithm '$ALGORITHM'" >&2
    echo "Available algorithms: ${!ALGORITHM_SCRIPTS[@]}" >&2
    exit 1
fi

# Validate dataset
if ! validate_dataset "$DATASET"; then
    echo "Error: Dataset validation failed" >&2
    list_datasets
    exit 1
fi

# Get script path
SCRIPT_NAME="${ALGORITHM_SCRIPTS[$ALGORITHM]}"
SCRIPT_PATH="${SCRIPT_DIR}/${SCRIPT_NAME}"

if [[ ! -f "$SCRIPT_PATH" ]]; then
    echo "Error: Script not found: $SCRIPT_PATH" >&2
    exit 1
fi

# Auto-select script based on dataset client count if algorithm is generic
CLIENT_COUNT=$(get_client_count "$DATASET")
if [[ "$ALGORITHM" == "fedavg" && "$CLIENT_COUNT" == "50" ]]; then
    SCRIPT_NAME="run_fedavg_50clients.sh"
    SCRIPT_PATH="${SCRIPT_DIR}/${SCRIPT_NAME}"
fi

echo "=========================================="
echo "Federated Learning Training Driver"
echo "=========================================="
echo "Algorithm: $ALGORITHM"
echo "Dataset: $DATASET ($CLIENT_COUNT clients)"
echo "Script: $SCRIPT_NAME"
echo "Extra Args: $@"
echo "=========================================="

# Execute the training script
echo "Executing: bash $SCRIPT_PATH $DATASET $@"
exec bash "$SCRIPT_PATH" "$DATASET" "$@"