#!/bin/bash

# Parallel Experiment Launcher - Launches all experiments simultaneously across all GPUs

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

echo "🚀 Starting ALL experiments in parallel across GPUs 0,1,2,4,5,6,7"
echo "Timestamp: $TIMESTAMP"
echo ""

# Launch all experiments simultaneously
echo "Phase 1: Priority Algorithms (9 experiments)"

# FedAvg
tmux new-session -d -s "fedavg_10_gpu0" "cd $SCRIPT_DIR && sed 's/CUDA_VISIBLE_DEVICES=.*/CUDA_VISIBLE_DEVICES=0/' run_fedavg_10clients.sh | bash"
tmux new-session -d -s "fedavg_25_gpu1" "cd $SCRIPT_DIR && sed 's/CUDA_VISIBLE_DEVICES=.*/CUDA_VISIBLE_DEVICES=1/' run_fedavg_25clients.sh | bash"
tmux new-session -d -s "fedavg_50_gpu2" "cd $SCRIPT_DIR && sed 's/CUDA_VISIBLE_DEVICES=.*/CUDA_VISIBLE_DEVICES=2/' run_fedavg_50clients.sh | bash"

# FedProx  
tmux new-session -d -s "fedprox_10_gpu4" "cd $SCRIPT_DIR && sed 's/CUDA_VISIBLE_DEVICES=.*/CUDA_VISIBLE_DEVICES=4/' run_fedprox_10clients.sh | bash"
tmux new-session -d -s "fedprox_25_gpu5" "cd $SCRIPT_DIR && sed 's/CUDA_VISIBLE_DEVICES=.*/CUDA_VISIBLE_DEVICES=5/' run_fedprox_25clients.sh | bash"
tmux new-session -d -s "fedprox_50_gpu6" "cd $SCRIPT_DIR && sed 's/CUDA_VISIBLE_DEVICES=.*/CUDA_VISIBLE_DEVICES=6/' run_fedprox_50clients.sh | bash"

# Hetero-FedAvg
tmux new-session -d -s "hetero_10_gpu7" "cd $SCRIPT_DIR && sed 's/CUDA_VISIBLE_DEVICES=.*/CUDA_VISIBLE_DEVICES=7/' run_hetero_fedavg_10clients.sh | bash"
tmux new-session -d -s "hetero_25_gpu0" "cd $SCRIPT_DIR && sed 's/CUDA_VISIBLE_DEVICES=.*/CUDA_VISIBLE_DEVICES=0/' run_hetero_fedavg_25clients.sh | bash"
tmux new-session -d -s "hetero_50_gpu1" "cd $SCRIPT_DIR && sed 's/CUDA_VISIBLE_DEVICES=.*/CUDA_VISIBLE_DEVICES=1/' run_hetero_fedavg_50clients.sh | bash"

echo "✅ Launched 9 priority experiments:"
echo "  GPU 0: FedAvg 10 clients, Hetero-FedAvg 25 clients"
echo "  GPU 1: FedAvg 25 clients, Hetero-FedAvg 50 clients"  
echo "  GPU 2: FedAvg 50 clients"
echo "  GPU 4: FedProx 10 clients"
echo "  GPU 5: FedProx 25 clients"
echo "  GPU 6: FedProx 50 clients"
echo "  GPU 7: Hetero-FedAvg 10 clients"
echo ""

sleep 5

echo "Phase 2: Addon Algorithms (3 experiments) - Starting in 30 seconds..."
echo ""

# Wait a bit then start addon algorithms
sleep 30

# Addon algorithms
tmux new-session -d -s "addon_10_gpu2" "cd $SCRIPT_DIR && sed 's/CUDA_VISIBLE_DEVICES=.*/CUDA_VISIBLE_DEVICES=2/' run_addon_algorithms_10clients.sh | bash"
tmux new-session -d -s "addon_25_gpu4" "cd $SCRIPT_DIR && sed 's/CUDA_VISIBLE_DEVICES=.*/CUDA_VISIBLE_DEVICES=4/' run_addon_algorithms_25clients.sh | bash" 
tmux new-session -d -s "addon_50_gpu5" "cd $SCRIPT_DIR && sed 's/CUDA_VISIBLE_DEVICES=.*/CUDA_VISIBLE_DEVICES=5/' run_addon_algorithms_50clients.sh | bash"

echo "✅ Launched 3 addon experiments:"
echo "  GPU 2: Addon algorithms 10 clients"
echo "  GPU 4: Addon algorithms 25 clients"
echo "  GPU 5: Addon algorithms 50 clients"
echo ""

echo "🎉 ALL 12 EXPERIMENTS LAUNCHED!"
echo ""
echo "Monitor with:"
echo "  tmux list-sessions"
echo "  nvidia-smi"
echo "  bash $SCRIPT_DIR/monitor_experiments.sh"
echo ""
echo "Results will be in: $(dirname $SCRIPT_DIR)/results/"