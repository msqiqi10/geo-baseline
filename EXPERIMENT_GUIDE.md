# Federated Learning Experiment Guide

## 🎯 Overview
Complete setup for running federated learning experiments across multiple algorithms and datasets with GPU parallelization.

## 📊 Available Experiments

### Datasets (all using same training parameters):
- **10 clients**: `federated_partition_shared_10clients` 
- **25 clients**: `federated_partition_shared_25clients`
- **50 clients**: `federated_partition_shared_50clients`

### Algorithms:
- **Priority Algorithms** (run first):
  - FedAvg (Federated Averaging)
  - FedProx (Federated Proximal)  
  - Hetero-FedAvg (Heterogeneous Federated Averaging)

- **Addon Algorithms** (run after priority):
  - Hierarchical3D-FedAvg
  - HyperFLAW (Weather-Aware)
  - FedSTO (Two-Stage Selective Training)

### Training Parameters (unified across all experiments):
- **Rounds**: 10
- **Local Epochs**: 5
- **Batch Size**: 12
- **Image Size**: 640
- **Cache**: disk
- **Seed**: 42

## 🚀 Quick Start

### Option 1: Run All Experiments (Recommended)
```bash
# Run all algorithms on all datasets with GPU parallelization
bash /home/zzz0054/geo-trax/baselines/scripts/run_all_experiments.sh

# Monitor progress in another terminal
bash /home/zzz0054/geo-trax/baselines/scripts/monitor_experiments.sh
```

### Option 2: Run Individual Experiments
```bash
# FedAvg
bash /home/zzz0054/geo-trax/baselines/scripts/run_fedavg_10clients.sh
bash /home/zzz0054/geo-trax/baselines/scripts/run_fedavg_25clients.sh
bash /home/zzz0054/geo-trax/baselines/scripts/run_fedavg_50clients.sh

# FedProx
bash /home/zzz0054/geo-trax/baselines/scripts/run_fedprox_10clients.sh
bash /home/zzz0054/geo-trax/baselines/scripts/run_fedprox_25clients.sh
bash /home/zzz0054/geo-trax/baselines/scripts/run_fedprox_50clients.sh

# Hetero-FedAvg
bash /home/zzz0054/geo-trax/baselines/scripts/run_hetero_fedavg_10clients.sh
bash /home/zzz0054/geo-trax/baselines/scripts/run_hetero_fedavg_25clients.sh
bash /home/zzz0054/geo-trax/baselines/scripts/run_hetero_fedavg_50clients.sh

# Addon Algorithms
bash /home/zzz0054/geo-trax/baselines/scripts/run_addon_algorithms_10clients.sh
bash /home/zzz0054/geo-trax/baselines/scripts/run_addon_algorithms_25clients.sh
bash /home/zzz0054/geo-trax/baselines/scripts/run_addon_algorithms_50clients.sh
```

## 🖥️ GPU Usage
- **Available GPUs**: 0, 1, 2, 4, 5, 6, 7 (excluding GPU 3)
- **Automatic allocation**: Scripts use round-robin GPU assignment
- **Parallel execution**: Multiple experiments run simultaneously via tmux

## 📈 Monitoring

### Real-time Monitor
```bash
bash /home/zzz0054/geo-trax/baselines/scripts/monitor_experiments.sh
# Interactive dashboard with GPU usage, sessions, logs, and results
```

### Quick Status Checks
```bash
# One-time status
bash /home/zzz0054/geo-trax/baselines/scripts/monitor_experiments.sh --once

# GPU usage only
bash /home/zzz0054/geo-trax/baselines/scripts/monitor_experiments.sh --gpu

# Active sessions
bash /home/zzz0054/geo-trax/baselines/scripts/monitor_experiments.sh --sessions

# Results summary
bash /home/zzz0054/geo-trax/baselines/scripts/monitor_experiments.sh --results
```

### Manual tmux Session Management
```bash
# List active sessions
tmux list-sessions

# Attach to specific session
tmux attach-session -t run_fedavg_10clients_gpu0

# Kill specific session
tmux kill-session -t session_name

# Kill all FL sessions
bash /home/zzz0054/geo-trax/baselines/scripts/run_all_experiments.sh --cleanup
```

## 📂 Output Structure
```
results/
├── runs_fedavg_10clients_YYYYMMDD_HHMMSS/
│   ├── fedavg_10clients_metrics_YYYYMMDD_HHMMSS.csv
│   └── [training artifacts]
├── runs_fedprox_25clients_YYYYMMDD_HHMMSS/
├── runs_hetero_fedavg_50clients_YYYYMMDD_HHMMSS/
└── ...

logs/
├── run_all_YYYYMMDD_HHMMSS/
│   ├── run_fedavg_10clients_gpu0.log
│   ├── run_fedprox_25clients_gpu1.log
│   └── ...
```

## 🔧 Utilities

### Test Setup
```bash
# Validate complete setup before running experiments
bash /home/zzz0054/geo-trax/baselines/scripts/test_setup.sh
```

### Help and Status
```bash
# Master script help
bash /home/zzz0054/geo-trax/baselines/scripts/run_all_experiments.sh --help

# Show current experiment status
bash /home/zzz0054/geo-trax/baselines/scripts/run_all_experiments.sh --status

# Monitor help
bash /home/zzz0054/geo-trax/baselines/scripts/monitor_experiments.sh --help
```

## ⚡ Execution Flow

The master script runs in two phases:

### Phase 1: Priority Algorithms (Parallel)
- FedAvg, FedProx, Hetero-FedAvg
- All client counts (10, 25, 50)
- Distributed across GPUs
- Waits for completion before Phase 2

### Phase 2: Addon Algorithms (Parallel)  
- Hierarchical3D, HyperFLAW, FedSTO
- All client counts (10, 25, 50)
- Runs after Phase 1 completes

## 📊 Expected Results

Each experiment generates:
- **Metrics CSV**: Round-by-round performance metrics
- **Model weights**: Trained model checkpoints
- **Training logs**: Detailed execution logs
- **Evaluation results**: Test set performance

Key metrics tracked:
- `metrics/mAP50(B)`: Mean Average Precision at IoU 0.5
- `metrics/mAP50-95(B)`: Mean Average Precision averaged over IoU 0.5-0.95
- `metrics/precision(B)`: Precision for bounding box detection
- `metrics/recall(B)`: Recall for bounding box detection

## 🚨 Troubleshooting

### Common Issues
1. **GPU out of memory**: Reduce batch size in individual scripts
2. **Dataset not found**: Verify paths in test_setup.sh output
3. **Tmux sessions not starting**: Check GPU availability with `nvidia-smi`
4. **Scripts not executable**: Run `chmod +x /home/zzz0054/geo-trax/baselines/scripts/*.sh`

### Debug Commands
```bash
# Check GPU memory
nvidia-smi

# View experiment logs
tail -f /home/zzz0054/geo-trax/baselines/logs/run_all_*/script_name.log

# Check tmux sessions
tmux list-sessions | grep -E "(fedavg|fedprox|hetero|addon)"
```

---

**Ready to run? Start with:**
```bash
bash /home/zzz0054/geo-trax/baselines/scripts/run_all_experiments.sh
```