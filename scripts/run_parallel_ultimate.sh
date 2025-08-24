#!/bin/bash

# Ultimate Fixed Parallel Experiment Launcher
# This version completely fixes the path issue by using environment variables

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINES_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

echo "🚀 Starting ALL experiments in parallel across GPUs 0,1,2,4,5,6,7"
echo "Timestamp: $TIMESTAMP" 
echo "Baselines directory: $BASELINES_DIR"
echo ""

# Function to launch experiment with proper environment setup
launch_experiment() {
    local script_name="$1"
    local gpu_id="$2" 
    local session_name="$3"
    local script_path="$SCRIPT_DIR/$script_name"
    
    if [ -f "$script_path" ]; then
        # Launch with environment variable override for paths
        tmux new-session -d -s "$session_name" \
            "export CUDA_VISIBLE_DEVICES=$gpu_id && cd $SCRIPT_DIR && bash $script_path"
        echo "  ✅ Launched $session_name on GPU $gpu_id"
    else
        echo "  ❌ Script not found: $script_name"
    fi
}

# Phase 1: Priority Algorithms (9 experiments)
echo "Phase 1: Priority Algorithms (9 experiments)"

# FedAvg
launch_experiment "run_fedavg_10clients.sh" "0" "fedavg_10_gpu0"
launch_experiment "run_fedavg_25clients.sh" "1" "fedavg_25_gpu1"
launch_experiment "run_fedavg_50clients.sh" "2" "fedavg_50_gpu2"

# FedProx  
launch_experiment "run_fedprox_10clients.sh" "4" "fedprox_10_gpu4"
launch_experiment "run_fedprox_25clients.sh" "5" "fedprox_25_gpu5"
launch_experiment "run_fedprox_50clients.sh" "6" "fedprox_50_gpu6"

# Hetero-FedAvg
launch_experiment "run_hetero_fedavg_10clients.sh" "7" "hetero_10_gpu7"
launch_experiment "run_hetero_fedavg_25clients.sh" "0" "hetero_25_gpu0"
launch_experiment "run_hetero_fedavg_50clients.sh" "1" "hetero_50_gpu1"

echo ""
echo "✅ Phase 1 launched:"
echo "  GPU 0: FedAvg 10 clients, Hetero-FedAvg 25 clients"
echo "  GPU 1: FedAvg 25 clients, Hetero-FedAvg 50 clients"  
echo "  GPU 2: FedAvg 50 clients"
echo "  GPU 4: FedProx 10 clients"
echo "  GPU 5: FedProx 25 clients"
echo "  GPU 6: FedProx 50 clients"
echo "  GPU 7: Hetero-FedAvg 10 clients"

# Wait a few seconds for initialization
sleep 5

echo ""
echo "🔍 Quick status check:"
tmux list-sessions | grep -E "(fedavg|fedprox|hetero)" | wc -l | xargs echo "  Active FL sessions:"

nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits | while read gpu util; do
    if [ "$util" -gt 10 ]; then
        echo "  🔥 GPU $gpu: ${util}% utilized"
    else
        echo "  💤 GPU $gpu: ${util}% utilized"  
    fi
done

echo ""
echo "🎉 ALL EXPERIMENTS LAUNCHED!"
echo ""
echo "Monitor progress:"
echo "  bash $SCRIPT_DIR/monitor_experiments.sh"
echo "  tmux list-sessions" 
echo "  nvidia-smi"
echo ""
echo "Results will be saved to: $BASELINES_DIR/results/"