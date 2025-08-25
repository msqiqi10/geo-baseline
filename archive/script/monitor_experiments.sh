#!/bin/bash

# Experiment Monitoring Script
# Provides real-time monitoring of federated learning experiments

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINES_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

show_header() {
    clear
    echo -e "${BLUE}================================================================${NC}"
    echo -e "${BLUE}      🖥️  Federated Learning Experiments Monitor${NC}"
    echo -e "${BLUE}================================================================${NC}"
    echo -e "📅 $(date)"
    echo -e "📁 Base: ${BASELINES_DIR}"
    echo ""
}

show_gpu_usage() {
    echo -e "${YELLOW}🔥 GPU Usage:${NC}"
    nvidia-smi --query-gpu=index,name,temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | \
    while IFS=',' read -r index name temp util mem_used mem_total; do
        # Color code GPU usage
        if [ "$util" -gt 80 ]; then
            color=$RED
        elif [ "$util" -gt 50 ]; then
            color=$YELLOW  
        elif [ "$util" -gt 10 ]; then
            color=$GREEN
        else
            color=$NC
        fi
        
        echo -e "  GPU $index: ${color}${util}% util${NC}, ${temp}°C, ${mem_used}/${mem_total} MB"
    done
    echo ""
}

show_tmux_sessions() {
    echo -e "${CYAN}🖥️  Active Experiment Sessions:${NC}"
    
    if ! tmux list-sessions &>/dev/null; then
        echo "  No tmux sessions running"
        return
    fi
    
    local fl_sessions=$(tmux list-sessions 2>/dev/null | grep -E "(fedavg|fedprox|hetero|addon)" || true)
    
    if [ -z "$fl_sessions" ]; then
        echo "  No federated learning sessions active"
    else
        echo "$fl_sessions" | while IFS=: read -r session_name status; do
            # Extract algorithm and client info from session name
            if [[ $session_name =~ (fedavg|fedprox|hetero|addon).*([0-9]+)clients ]]; then
                algo="${session_name%%_*}"
                clients=$(echo "$session_name" | grep -o '[0-9]\+clients')
                gpu=$(echo "$session_name" | grep -o 'gpu[0-9]\+')
                
                case $algo in
                    "fedavg") color=$GREEN ;;
                    "fedprox") color=$BLUE ;;
                    "hetero") color=$PURPLE ;;
                    "addon") color=$YELLOW ;;
                    *) color=$NC ;;
                esac
                
                echo -e "  ${color}●${NC} $session_name (${clients}, ${gpu})"
            else
                echo -e "  ${NC}● $session_name"
            fi
        done
    fi
    echo ""
}

show_recent_logs() {
    echo -e "${GREEN}📝 Recent Log Activity:${NC}"
    
    local log_dirs=()
    while IFS= read -r -d '' dir; do
        log_dirs+=("$dir")
    done < <(find "${BASELINES_DIR}/logs" -name "run_all_*" -type d -print0 2>/dev/null | head -z -3)
    
    if [ ${#log_dirs[@]} -eq 0 ]; then
        echo "  No recent logs found"
        echo ""
        return
    fi
    
    # Show logs from most recent run
    local latest_log_dir="${log_dirs[-1]}"
    echo "  📂 Latest logs: $(basename "$latest_log_dir")"
    
    if [ -d "$latest_log_dir" ]; then
        local log_files=()
        while IFS= read -r -d '' file; do
            log_files+=("$file")
        done < <(find "$latest_log_dir" -name "*.log" -type f -print0 2>/dev/null)
        
        for log_file in "${log_files[@]}"; do
            local basename_log=$(basename "$log_file" .log)
            local lines=$(wc -l < "$log_file" 2>/dev/null || echo "0")
            local size=$(du -h "$log_file" 2>/dev/null | cut -f1 || echo "0")
            
            # Get last activity
            local last_modified=$(stat -c %Y "$log_file" 2>/dev/null || echo "0")
            local current_time=$(date +%s)
            local time_diff=$((current_time - last_modified))
            
            if [ $time_diff -lt 60 ]; then
                activity="${GREEN}Active (${time_diff}s ago)${NC}"
            elif [ $time_diff -lt 300 ]; then
                activity="${YELLOW}Recent (${time_diff}s ago)${NC}"
            else
                activity="${RED}Stale (${time_diff}s ago)${NC}"
            fi
            
            echo -e "    📄 $basename_log: $lines lines, $size - $activity"
        done
    fi
    echo ""
}

show_results_summary() {
    echo -e "${PURPLE}📊 Results Summary:${NC}"
    
    local results_dir="${BASELINES_DIR}/results"
    if [ ! -d "$results_dir" ]; then
        echo "  No results directory found"
        echo ""
        return
    fi
    
    # Count completed experiments by algorithm and client count
    declare -A experiment_counts
    
    for result_dir in "$results_dir"/runs_*clients_*/; do
        if [ -d "$result_dir" ]; then
            local dirname=$(basename "$result_dir")
            if [[ $dirname =~ runs_([^_]+)_([0-9]+clients) ]]; then
                local algo="${BASH_REMATCH[1]}"
                local clients="${BASH_REMATCH[2]}"
                local key="${algo}_${clients}"
                experiment_counts[$key]=$((${experiment_counts[$key]:-0} + 1))
            fi
        fi
    done
    
    # Display counts
    local total_experiments=0
    for key in "${!experiment_counts[@]}"; do
        IFS='_' read -ra parts <<< "$key"
        local algo="${parts[0]}"
        local clients="${parts[1]}"
        local count="${experiment_counts[$key]}"
        
        case $algo in
            "fedavg") color=$GREEN ;;
            "fedprox") color=$BLUE ;;
            "hetero") color=$PURPLE ;;
            "addon") color=$YELLOW ;;
            *) color=$NC ;;
        esac
        
        echo -e "  ${color}▶${NC} $algo ($clients): $count completed"
        total_experiments=$((total_experiments + count))
    done
    
    echo -e "  📈 Total completed experiments: $total_experiments"
    echo ""
}

show_experiment_progress() {
    echo -e "${BLUE}🚀 Current Experiment Progress:${NC}"
    
    # Look for recent CSV files to show progress
    local csv_files=()
    while IFS= read -r -d '' file; do
        csv_files+=("$file")
    done < <(find "${BASELINES_DIR}/results" -name "*metrics*.csv" -type f -newermt "-1 hour" -print0 2>/dev/null)
    
    if [ ${#csv_files[@]} -eq 0 ]; then
        echo "  No recent metrics files found"
    else
        echo "  Recent experiment metrics:"
        for csv_file in "${csv_files[@]:0:5}"; do  # Show only first 5
            local basename_csv=$(basename "$csv_file")
            local lines=$(($(wc -l < "$csv_file" 2>/dev/null || echo "1") - 1))  # Subtract header
            local last_modified=$(stat -c %m "$csv_file" 2>/dev/null || echo "unknown")
            
            if [ $lines -gt 0 ]; then
                # Try to extract the last round information
                local last_line=$(tail -n 1 "$csv_file" 2>/dev/null)
                local round_info=$(echo "$last_line" | cut -d',' -f1 2>/dev/null || echo "?")
                echo -e "    📈 $basename_csv: Round $round_info/$lines (updated: $last_modified)"
            else
                echo -e "    📄 $basename_csv: Starting... (updated: $last_modified)"
            fi
        done
    fi
    echo ""
}

monitor_loop() {
    while true; do
        show_header
        show_gpu_usage
        show_tmux_sessions  
        show_recent_logs
        show_experiment_progress
        show_results_summary
        
        echo -e "${CYAN}Commands: [q]uit, [r]efresh now, [l]ogs, [s]essions${NC}"
        echo -e "Auto-refresh in 30s..."
        
        # Non-blocking read with timeout
        if read -t 30 -n 1 cmd; then
            case $cmd in
                'q'|'Q')
                    echo -e "\n👋 Exiting monitor..."
                    exit 0
                    ;;
                'r'|'R')
                    continue
                    ;;
                'l'|'L')
                    echo -e "\n📂 Available log directories:"
                    ls -la "${BASELINES_DIR}/logs/" 2>/dev/null || echo "No logs directory"
                    echo ""
                    read -p "Press Enter to continue..."
                    ;;
                's'|'S')
                    echo -e "\n🖥️  All tmux sessions:"
                    tmux list-sessions 2>/dev/null || echo "No tmux sessions"
                    echo ""
                    read -p "Press Enter to continue..."
                    ;;
            esac
        fi
    done
}

# Command line options
case "${1:-}" in
    "--help"|"-h")
        echo "Federated Learning Experiment Monitor"
        echo ""
        echo "Usage: $0 [OPTION]"
        echo ""
        echo "Options:"
        echo "  (no args)    Start interactive monitoring"
        echo "  --once       Show status once and exit"
        echo "  --gpu        Show GPU usage only"
        echo "  --sessions   Show tmux sessions only" 
        echo "  --logs       Show recent logs only"
        echo "  --results    Show results summary only"
        echo "  --help       Show this help message"
        ;;
    "--once")
        show_header
        show_gpu_usage
        show_tmux_sessions
        show_recent_logs
        show_experiment_progress
        show_results_summary
        ;;
    "--gpu")
        show_gpu_usage
        ;;
    "--sessions")
        show_tmux_sessions
        ;;
    "--logs")
        show_recent_logs
        ;;
    "--results")
        show_results_summary
        ;;
    *)
        monitor_loop
        ;;
esac