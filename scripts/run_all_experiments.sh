#!/bin/bash

# Master Orchestrator Script for All Federated Learning Experiments
# Runs all algorithms (FedAvg, FedProx, Hetero-FedAvg, Addon) on all datasets (10, 25, 50 clients)
# Distributes across available GPUs (0,1,2,4,5,6,7) excluding GPU 3

set -e

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINES_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_DIR="${BASELINES_DIR}/logs/run_all_${TIMESTAMP}"

# Available GPUs (excluding GPU 3)
GPUS=(0 1 2 4 5 6 7)
GPU_COUNT=${#GPUS[@]}

# Experiment definitions - Sequential to avoid conflicts
declare -a PRIORITY_EXPERIMENTS=(
    "run_fedavg_10clients.sh:0"
    "run_fedavg_25clients.sh:1" 
    "run_fedavg_50clients.sh:2"
    "run_fedprox_10clients.sh:4"
    "run_fedprox_25clients.sh:5"
    "run_fedprox_50clients.sh:6"
    "run_hetero_fedavg_10clients.sh:7"
    "run_hetero_fedavg_25clients.sh:0"
    "run_hetero_fedavg_50clients.sh:1"
)

declare -a ADDON_EXPERIMENTS=(
    "run_addon_algorithms_10clients.sh:2"
    "run_addon_algorithms_25clients.sh:4"
    "run_addon_algorithms_50clients.sh:5"
)

# Helper functions
setup_logging() {
    mkdir -p "${LOG_DIR}"
    echo "Logging directory: ${LOG_DIR}"
}

update_gpu_in_script() {
    local script_path="$1"
    local gpu_id="$2"
    
    # Create a temporary script with the correct GPU
    local temp_script="${LOG_DIR}/$(basename ${script_path})"
    cp "${script_path}" "${temp_script}"
    
    # Update CUDA_VISIBLE_DEVICES in the temp script
    sed -i "s/export CUDA_VISIBLE_DEVICES=.*/export CUDA_VISIBLE_DEVICES=${gpu_id}/" "${temp_script}"
    
    echo "${temp_script}"
}

run_experiment() {
    local script_name="$1"
    local gpu_id="$2"
    local phase="$3"
    
    echo "🚀 Starting ${script_name} on GPU ${gpu_id} (${phase})"
    
    local script_path="${SCRIPT_DIR}/${script_name}"
    local temp_script=$(update_gpu_in_script "${script_path}" "${gpu_id}")
    local log_file="${LOG_DIR}/${script_name%.*}_gpu${gpu_id}.log"
    local session_name="${script_name%.*}_gpu${gpu_id}"
    
    # Start tmux session
    tmux new-session -d -s "${session_name}" "bash ${temp_script} 2>&1 | tee ${log_file}"
    
    echo "📊 ${script_name} running in tmux session '${session_name}' on GPU ${gpu_id}"
    echo "📝 Logs: ${log_file}"
}

wait_for_completion() {
    local sessions=("$@")
    echo "⏳ Waiting for experiments to complete..."
    
    while true; do
        local running_count=0
        local completed_sessions=()
        local still_running=()
        
        for session in "${sessions[@]}"; do
            if tmux has-session -t "${session}" 2>/dev/null; then
                still_running+=("${session}")
                ((running_count++))
            else
                completed_sessions+=("${session}")
            fi
        done
        
        if [ ${running_count} -eq 0 ]; then
            echo "✅ All experiments completed!"
            break
        fi
        
        echo "📈 Progress: ${#completed_sessions[@]}/${#sessions[@]} completed, ${running_count} still running"
        echo "🔄 Still running: ${still_running[*]}"
        sleep 30
    done
}

show_progress() {
    echo ""
    echo "=========================================="
    echo "📊 Current Experiment Status"
    echo "=========================================="
    
    # List all tmux sessions
    if tmux list-sessions &>/dev/null; then
        echo "🖥️  Active tmux sessions:"
        tmux list-sessions | grep -E "(fedavg|fedprox|hetero|addon)" || echo "No federated learning sessions running"
    else
        echo "No tmux sessions active"
    fi
    
    echo ""
    echo "💾 Log files in: ${LOG_DIR}"
    echo "📁 Results will be saved in: ${BASELINES_DIR}/results/"
    echo "=========================================="
}

cleanup_sessions() {
    echo "🧹 Cleaning up tmux sessions..."
    tmux list-sessions 2>/dev/null | grep -E "(fedavg|fedprox|hetero|addon)" | cut -d: -f1 | xargs -I {} tmux kill-session -t {} 2>/dev/null || true
}

# Main execution
main() {
    echo "🎯 Master Federated Learning Experiment Orchestrator"
    echo "📅 Started: $(date)"
    echo "🖥️  Available GPUs: ${GPUS[*]} (excluding GPU 3)"
    echo "📁 Base directory: ${BASELINES_DIR}"
    echo ""
    
    setup_logging
    
    # Phase 1: Priority algorithms (FedAvg, FedProx, Hetero-FedAvg)
    echo "🥇 Phase 1: Priority Algorithms (FedAvg, FedProx, Hetero-FedAvg)"
    echo "=========================================="
    
    local priority_sessions=()
    
    for experiment in "${PRIORITY_EXPERIMENTS[@]}"; do
        IFS=':' read -ra PARTS <<< "$experiment"
        script_name="${PARTS[0]}"
        gpu_id="${PARTS[1]}"
        
        run_experiment "${script_name}" "${gpu_id}" "Priority"
        
        # Extract session name
        session_name="${script_name%.*}_gpu${gpu_id}"
        priority_sessions+=("${session_name}")
        
        sleep 5  # Brief delay between launches
    done
    
    # Wait for priority experiments to complete
    wait_for_completion "${priority_sessions[@]}"
    
    echo ""
    echo "🎉 Priority experiments completed! Starting addon algorithms..."
    sleep 10
    
    # Phase 2: Addon algorithms
    echo ""
    echo "🔬 Phase 2: Addon Algorithms (Hierarchical3D, HyperFLAW, FedSTO)"
    echo "=========================================="
    
    local addon_sessions=()
    
    for experiment in "${ADDON_EXPERIMENTS[@]}"; do
        IFS=':' read -ra PARTS <<< "$experiment"
        script_name="${PARTS[0]}"
        gpu_id="${PARTS[1]}"
        
        run_experiment "${script_name}" "${gpu_id}" "Addon"
        
        # Extract session name
        session_name="${script_name%.*}_gpu${gpu_id}"
        addon_sessions+=("${session_name}")
        
        sleep 5
    done
    
    # Wait for addon experiments to complete
    wait_for_completion "${addon_sessions[@]}"
    
    # Final summary
    echo ""
    echo "🏆 ALL EXPERIMENTS COMPLETED SUCCESSFULLY!"
    echo "📅 Finished: $(date)"
    echo "📊 Total experiments: $((${#PRIORITY_EXPERIMENTS[@]} + ${#ADDON_EXPERIMENTS[@]}))"
    echo "📁 Results directory: ${BASELINES_DIR}/results/"
    echo "📝 Logs directory: ${LOG_DIR}"
    echo ""
    echo "Results summary:"
    echo "├── FedAvg: 10, 25, 50 clients"
    echo "├── FedProx: 10, 25, 50 clients" 
    echo "├── Hetero-FedAvg: 10, 25, 50 clients"
    echo "└── Addon Algorithms: 10, 25, 50 clients"
    echo "    ├── Hierarchical3D FedAvg"
    echo "    ├── HyperFLAW"
    echo "    └── FedSTO"
    echo ""
    
    # Show final directory structure
    echo "📂 Generated results structure:"
    find "${BASELINES_DIR}/results" -name "*clients_*" -type d 2>/dev/null | head -20 | sort || echo "Results directories will appear here"
}

# Signal handlers
trap 'echo "⚠️  Interrupted! Cleaning up..."; cleanup_sessions; exit 1' INT TERM

# Show progress on USR1 signal
trap 'show_progress' USR1

# Run main function
if [ "$1" == "--status" ]; then
    show_progress
elif [ "$1" == "--cleanup" ]; then
    cleanup_sessions
elif [ "$1" == "--help" ]; then
    echo "Usage:"
    echo "  $0           - Run all experiments"
    echo "  $0 --status  - Show current status"
    echo "  $0 --cleanup - Clean up tmux sessions"
    echo "  $0 --help    - Show this help"
    echo ""
    echo "To monitor progress while running:"
    echo "  kill -USR1 <pid>  (send signal to show progress)"
    echo "  tmux list-sessions (show active sessions)"
    echo "  tail -f ${BASELINES_DIR}/logs/run_all_*/script_name.log"
else
    main
fi