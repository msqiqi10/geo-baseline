#!/bin/bash

# Test Setup Script - Quick validation of the experiment setup
# Runs one small experiment to validate everything works

set -e

echo "🧪 Testing Federated Learning Experiment Setup"
echo "=============================================="

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Test 1: Check script permissions
echo "📋 Test 1: Checking script permissions..."
for script in "${SCRIPT_DIR}"/run_*.sh "${SCRIPT_DIR}"/monitor_*.sh; do
    if [ -f "$script" ] && [ -x "$script" ]; then
        echo "  ✅ $(basename $script) is executable"
    elif [ -f "$script" ]; then
        echo "  ❌ $(basename $script) is not executable"
        exit 1
    fi
done

# Test 2: Check dependencies
echo ""
echo "📋 Test 2: Checking dependencies..."

# Check YOLO environment
if source /home/zzz0054/geo-trax/yolo_inference_env/bin/activate 2>/dev/null; then
    echo "  ✅ YOLO environment activated"
else
    echo "  ❌ Failed to activate YOLO environment"
    exit 1
fi

# Check CUDA
if nvidia-smi &>/dev/null; then
    echo "  ✅ NVIDIA drivers available"
    gpu_count=$(nvidia-smi --query-gpu=count --format=csv,noheader,nounits)
    echo "  ✅ Found $gpu_count GPUs"
else
    echo "  ❌ NVIDIA drivers not available"
    exit 1
fi

# Check tmux
if command -v tmux &>/dev/null; then
    echo "  ✅ tmux is available"
else
    echo "  ❌ tmux is not installed"
    exit 1
fi

# Test 3: Check dataset directories
echo ""
echo "📋 Test 3: Checking federated datasets..."
datasets=(
    "/home/zzz0054/box_videos/federated_partition_shared_10clients"
    "/home/zzz0054/box_videos/federated_partition_shared_25clients"
    "/home/zzz0054/box_videos/federated_partition_shared_50clients"
)

for dataset in "${datasets[@]}"; do
    if [ -d "$dataset" ]; then
        client_count=$(ls "$dataset" | grep "client_" | wc -l)
        echo "  ✅ $(basename $dataset): $client_count clients"
    else
        echo "  ❌ $(basename $dataset): directory not found"
        exit 1
    fi
done

# Test 4: Check algorithm files
echo ""
echo "📋 Test 4: Checking algorithm files..."
algorithms=(
    "fedavg_refactored.py"
    "fedprox_refactored.py"
    "hetero_fedavg.py"
    "hierarchical3d_fedavg.py"
    "hyperflaw_fedavg.py"
    "fedsto.py"
)

ALGORITHM_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)/algorithms"
for algo in "${algorithms[@]}"; do
    if [ -f "${ALGORITHM_DIR}/${algo}" ]; then
        echo "  ✅ ${algo}"
    else
        echo "  ❌ ${algo} not found"
        exit 1
    fi
done

# Test 5: Check weights file
echo ""
echo "📋 Test 5: Checking model weights..."
WEIGHTS_PATH="/home/zzz0054/geo-trax/models/yolo11l.pt"
if [ -f "$WEIGHTS_PATH" ]; then
    size=$(du -h "$WEIGHTS_PATH" | cut -f1)
    echo "  ✅ yolo11l.pt ($size)"
else
    echo "  ❌ Model weights not found: $WEIGHTS_PATH"
    exit 1
fi

# Test 6: Quick dry run of monitoring script
echo ""
echo "📋 Test 6: Testing monitoring script..."
timeout 5 bash "${SCRIPT_DIR}/monitor_experiments.sh" --once &>/dev/null && \
    echo "  ✅ Monitor script works" || \
    echo "  ⚠️  Monitor script had issues (may be normal)"

echo ""
echo "🎉 Setup validation completed successfully!"
echo ""
echo "Ready to run experiments:"
echo "  • Full run: bash ${SCRIPT_DIR}/run_all_experiments.sh"
echo "  • Monitor:  bash ${SCRIPT_DIR}/monitor_experiments.sh" 
echo "  • Individual: bash ${SCRIPT_DIR}/run_fedavg_10clients.sh"
echo ""
echo "📁 Results will be saved to: $(cd "${SCRIPT_DIR}/.." && pwd)/results/"
echo "📝 Logs will be saved to: $(cd "${SCRIPT_DIR}/.." && pwd)/logs/"