#!/bin/bash

# Dataset Configuration File
# Defines all available federated learning datasets

# Dataset registry - associative array pattern
declare -A DATASETS

# 10 clients datasets
DATASETS["box_videos_10"]="/home/zzz0054/box_videos/federated_partition_shared_10clients"
# DATASETS["geo_dataset_10"]="/home/zzz0054/geo_dataset/federated_dataset_10clients"  # Disabled - empty image files

# 50 clients datasets  
DATASETS["box_videos_50"]="/home/zzz0054/box_videos/federated_partition_shared_50clients_corrected"
# DATASETS["geo_dataset_50"]="/home/zzz0054/geo_dataset/federated_dataset_50clients"  # Disabled - empty image files

# Function to get dataset path
get_dataset_path() {
    local dataset_name="$1"
    echo "${DATASETS[$dataset_name]}"
}

# Function to validate dataset exists
validate_dataset() {
    local dataset_name="$1"
    local dataset_path="${DATASETS[$dataset_name]}"
    
    if [[ -z "$dataset_path" ]]; then
        echo "Error: Unknown dataset '$dataset_name'" >&2
        echo "Available datasets: ${!DATASETS[@]}" >&2
        return 1
    fi
    
    if [[ ! -d "$dataset_path" ]]; then
        echo "Error: Dataset directory not found: $dataset_path" >&2
        return 1
    fi
    
    return 0
}

# Function to extract client count from dataset name
get_client_count() {
    local dataset_name="$1"
    if [[ "$dataset_name" =~ _([0-9]+)$ ]]; then
        echo "${BASH_REMATCH[1]}"
    else
        echo "unknown"
    fi
}

# Function to list available datasets
list_datasets() {
    echo "Available datasets:"
    for dataset in "${!DATASETS[@]}"; do
        local client_count=$(get_client_count "$dataset")
        echo "  $dataset (${client_count} clients) -> ${DATASETS[$dataset]}"
    done
}