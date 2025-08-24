#!/bin/bash

# Final Fixed Parallel Experiment Launcher - Properly launches all experiments simultaneously across all GPUs
# This version fixes path resolution issues

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINES_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
TEMP_DIR="/tmp/federated_experiments_${TIMESTAMP}"
mkdir -p "$TEMP_DIR"

echo "🚀 Starting ALL experiments in parallel across GPUs 0,1,2,4,5,6,7"
echo "Timestamp: $TIMESTAMP"
echo "Temp directory: $TEMP_DIR"
echo "Baselines directory: $BASELINES_DIR"
echo ""

# Function to create a temporary script with specified GPU and fixed paths
create_gpu_script() {
    local original_script="$1"
    local gpu_id="$2"
    local temp_script="$TEMP_DIR/$(basename "$original_script")"
    
    # Copy original script and modify both GPU assignment and path resolution
    cp "$original_script" "$temp_script"
    
    # Fix the GPU assignment
    sed -i "s/export CUDA_VISIBLE_DEVICES=.*/export CUDA_VISIBLE_DEVICES=$gpu_id/" "$temp_script"
    
    # Fix the baselines directory path resolution to use absolute path
    sed -i "s|BASELINES_DIR=\"\$(cd \"\${SCRIPT_DIR}/../..\" && pwd)\"|BASELINES_DIR=\"$BASELINES_DIR\"|" "$temp_script"
    
    chmod +x "$temp_script"
    
    echo "$temp_script"
}

# Phase 1: Priority Algorithms (9 experiments)
echo "Phase 1: Priority Algorithms (9 experiments)"

# FedAvg
temp_script=$(create_gpu_script "$SCRIPT_DIR/run_fedavg_10clients.sh" "0")
tmux new-session -d -s "fedavg_10_gpu0" "bash $temp_script"

temp_script=$(create_gpu_script "$SCRIPT_DIR/run_fedavg_25clients.sh" "1") 
tmux new-session -d -s "fedavg_25_gpu1" "bash $temp_script"

temp_script=$(create_gpu_script "$SCRIPT_DIR/run_fedavg_50clients.sh" "2")
tmux new-session -d -s "fedavg_50_gpu2" "bash $temp_script"

# FedProx
temp_script=$(create_gpu_script "$SCRIPT_DIR/run_fedprox_10clients.sh" "4")
tmux new-session -d -s "fedprox_10_gpu4" "bash $temp_script"

temp_script=$(create_gpu_script "$SCRIPT_DIR/run_fedprox_25clients.sh" "5")
tmux new-session -d -s "fedprox_25_gpu5" "bash $temp_script"

temp_script=$(create_gpu_script "$SCRIPT_DIR/run_fedprox_50clients.sh" "6")
tmux new-session -d -s "fedprox_50_gpu6" "bash $temp_script"

# Hetero-FedAvg
temp_script=$(create_gpu_script "$SCRIPT_DIR/run_hetero_fedavg_10clients.sh" "7")
tmux new-session -d -s "hetero_10_gpu7" "bash $temp_script"

temp_script=$(create_gpu_script "$SCRIPT_DIR/run_hetero_fedavg_25clients.sh" "0")
tmux new-session -d -s "hetero_25_gpu0" "bash $temp_script"

temp_script=$(create_gpu_script "$SCRIPT_DIR/run_hetero_fedavg_50clients.sh" "1")
tmux new-session -d -s "hetero_50_gpu1" "bash $temp_script"

echo "✅ Launched 9 priority experiments:"
echo "  GPU 0: FedAvg 10 clients, Hetero-FedAvg 25 clients"
echo "  GPU 1: FedAvg 25 clients, Hetero-FedAvg 50 clients"  
echo "  GPU 2: FedAvg 50 clients"
echo "  GPU 4: FedProx 10 clients"
echo "  GPU 5: FedProx 25 clients"
echo "  GPU 6: FedProx 50 clients"
echo "  GPU 7: Hetero-FedAvg 10 clients"
echo ""

# Give experiments a moment to start
sleep 5

echo "🔍 Quick status check:"
nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits | while read gpu util; do
    if [ "$util" -gt 10 ]; then
        echo "  ✅ GPU $gpu: ${util}% utilized"
    else
        echo "  💤 GPU $gpu: ${util}% utilized"
    fi
done

echo ""
echo "Active tmux sessions:"
tmux list-sessions | grep -E "(fedavg|fedprox|hetero)" || echo "  No FL sessions found (may still be starting...)"

echo ""
echo "🎉 ALL PRIORITY EXPERIMENTS LAUNCHED!"
echo ""
echo "Monitor with:"
echo "  tmux list-sessions"
echo "  nvidia-smi"
echo "  bash $SCRIPT_DIR/monitor_experiments.sh"
echo ""
echo "Results will be in: $BASELINES_DIR/results/"
echo "Temp scripts in: $TEMP_DIR"
echo ""
echo "Note: Addon algorithms skipped (scripts not found)"