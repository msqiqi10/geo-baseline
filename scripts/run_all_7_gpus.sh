#!/bin/bash

# Launch all 7 experiments with proper delays to ensure they all start

echo "🚀 Starting all 7 experiments across GPUs 0,1,2,4,5,6,7"

# Start all experiments with small delays
tmux new-session -d -s "gpu0_fedavg10" "export CUDA_VISIBLE_DEVICES=0 && cd /home/zzz0054/geo-trax/baselines/scripts && bash run_fedavg_10clients.sh"
sleep 2

tmux new-session -d -s "gpu1_fedavg25" "export CUDA_VISIBLE_DEVICES=1 && cd /home/zzz0054/geo-trax/baselines/scripts && bash run_fedavg_25clients.sh"  
sleep 2

tmux new-session -d -s "gpu2_fedavg50" "export CUDA_VISIBLE_DEVICES=2 && cd /home/zzz0054/geo-trax/baselines/scripts && bash run_fedavg_50clients.sh"
sleep 2

tmux new-session -d -s "gpu4_fedprox10" "export CUDA_VISIBLE_DEVICES=4 && cd /home/zzz0054/geo-trax/baselines/scripts && bash run_fedprox_10clients.sh"
sleep 2

tmux new-session -d -s "gpu5_fedprox25" "export CUDA_VISIBLE_DEVICES=5 && cd /home/zzz0054/geo-trax/baselines/scripts && bash run_fedprox_25clients.sh"
sleep 2

tmux new-session -d -s "gpu6_fedprox50" "export CUDA_VISIBLE_DEVICES=6 && cd /home/zzz0054/geo-trax/baselines/scripts && bash run_fedprox_50clients.sh"
sleep 2

tmux new-session -d -s "gpu7_hetero10" "export CUDA_VISIBLE_DEVICES=7 && cd /home/zzz0054/geo-trax/baselines/scripts && bash run_hetero_fedavg_10clients.sh"

echo "✅ All 7 experiments launched:"
echo "  GPU 0: FedAvg 10 clients"
echo "  GPU 1: FedAvg 25 clients"  
echo "  GPU 2: FedAvg 50 clients"
echo "  GPU 4: FedProx 10 clients"
echo "  GPU 5: FedProx 25 clients"
echo "  GPU 6: FedProx 50 clients"
echo "  GPU 7: Hetero-FedAvg 10 clients"

sleep 10

echo ""
echo "Sessions:"
tmux list-sessions | grep gpu

echo ""
echo "GPU Usage:"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits