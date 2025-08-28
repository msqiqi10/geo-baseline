#!/bin/bash

set -euo pipefail

# Launch 4 new baseline algorithms in separate tmux sessions

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Algorithm to GPU mapping
declare -A ALGO_GPU_MAP=(
  ["fedmrl"]="0"
  ["fedproto"]="1" 
  ["fiarse"]="2"
  ["fedgen"]="4"
)

# Colors for better visibility
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}=========================================="
echo -e "Launching 4 New Baseline Algorithms in Tmux"
echo -e "==========================================${NC}"

for algo in fedmrl fedproto fiarse fedgen; do
  session_name="${algo}_gpu${ALGO_GPU_MAP[$algo]}"
  script_path="${SCRIPT_DIR}/alg_launchers/${algo}_gpu${ALGO_GPU_MAP[$algo]}.sh"
  
  echo -e "${YELLOW}Creating tmux session: ${session_name}${NC}"
  echo -e "${GREEN}Running script: ${script_path}${NC}"
  echo -e "${BLUE}GPU: ${ALGO_GPU_MAP[$algo]}${NC}"
  
  # Check if session already exists
  if tmux has-session -t "$session_name" 2>/dev/null; then
    echo -e "${RED}Session $session_name already exists. Killing it first.${NC}"
    tmux kill-session -t "$session_name"
  fi
  
  # Create new tmux session and run the script
  tmux new-session -d -s "$session_name" "bash $script_path"
  
  echo -e "${GREEN}✓ Started $session_name${NC}"
  echo ""
  
  # Small delay to avoid overwhelming the system
  sleep 2
done

echo -e "${BLUE}=========================================="
echo -e "All sessions started successfully!"
echo -e "=========================================="
echo -e "${YELLOW}Active tmux sessions:${NC}"
tmux list-sessions | grep -E "(fedmrl|fedproto|fiarse|fedgen)"

echo ""
echo -e "${YELLOW}To monitor sessions:${NC}"
echo "tmux attach-session -t fedmrl_gpu0"
echo "tmux attach-session -t fedproto_gpu1" 
echo "tmux attach-session -t fiarse_gpu2"
echo "tmux attach-session -t fedgen_gpu4"

echo ""
echo -e "${YELLOW}To kill all sessions when done:${NC}"
echo "tmux kill-session -t fedmrl_gpu0"
echo "tmux kill-session -t fedproto_gpu1"
echo "tmux kill-session -t fiarse_gpu2" 
echo "tmux kill-session -t fedgen_gpu4"

echo ""
echo -e "${GREEN}All experiments are running in background!${NC}"