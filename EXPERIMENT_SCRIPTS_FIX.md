# Experiment Scripts Organization Fix

## 🔧 Issue Identified

The 10-client experiment scripts in `scripts/experiments/` had incorrect path configurations:

### Problems Found:
1. **Wrong Algorithm Path**: `ALGORITHM_DIR="${SCRIPT_DIR}/algorithms"` 
   - Scripts were in `scripts/experiments/` but looking for `algorithms/` in same directory
   - Should point to `baselines/algorithms/`

2. **Incorrect Output Path**: `PROJECT_DIR="${SCRIPT_DIR}/runs_*"`
   - Results were going to `scripts/experiments/runs_*`
   - Should go to organized `results/` directory

3. **Missing Metrics Files**: Some scripts lacked proper metrics file paths

## ✅ Fixes Applied

### 1. Path Resolution Fixed
```bash
# OLD (broken)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ALGORITHM_DIR="${SCRIPT_DIR}/algorithms"
PROJECT_DIR="${SCRIPT_DIR}/runs_10clients"

# NEW (working)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINES_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ALGORITHM_DIR="${BASELINES_DIR}/algorithms"
PROJECT_DIR="${BASELINES_DIR}/results/runs_*_10clients"
```

### 2. Results Organization
All experiment outputs now go to organized `results/` directory:

```
results/
├── runs_fedavg_10clients/      # FedAvg standard experiment
├── runs_fedprox_10clients/     # FedProx standard experiment  
├── runs_hetero_fedavg_10clients/ # HeteroFedAvg standard experiment
└── runs_addon_algorithms/      # Research paper reproductions
```

### 3. Complete Metrics Tracking
Added proper metrics file paths to all experiments:
- `fedavg_10clients_metrics.csv`
- `fedprox_10clients_metrics.csv`
- `hetero_fedavg_10clients_metrics.csv`
- `hierarchical3d_metrics.csv`
- `hyperflaw_metrics.csv` 
- `fedsto_metrics.csv`

## 📋 Fixed Scripts

### Standard 10-Client Experiments
- ✅ `run_fedavg_10clients.sh` - FedAvg (GPU 7)
- ✅ `run_fedprox_10clients.sh` - FedProx (GPU 5) 
- ✅ `run_hetero_fedavg_10clients.sh` - HeteroFedAvg (GPU 6)

### Research Paper Reproductions
- ✅ `run_addon_algorithms.sh` - All 3 algorithms

## 🎯 GPU Assignment Strategy

**Current Live Experiments** (don't interfere):
- GPU 0: Live FedAvg 
- GPU 1: Live HeteroFedAvg
- GPU 2: Live FedProx

**Available for New Experiments**:
- GPU 5: FedProx 10-client
- GPU 6: HeteroFedAvg 10-client  
- GPU 7: FedAvg 10-client

## 🚀 Usage After Fix

All scripts now work correctly from baselines root:

```bash
# Run standard 10-client experiments
bash scripts/experiments/run_fedavg_10clients.sh
bash scripts/experiments/run_fedprox_10clients.sh
bash scripts/experiments/run_hetero_fedavg_10clients.sh

# Run research reproductions
bash scripts/experiments/run_addon_algorithms.sh
```

## 📊 Benefits

1. **Organized Results**: All outputs in `results/` directory
2. **No Path Errors**: Scripts find algorithms correctly
3. **Clear Separation**: Each experiment in its own directory
4. **Proper Metrics**: CSV files for all experiments
5. **GPU Management**: No conflicts with running experiments
6. **Documentation**: Updated README with clear structure

## ✅ Verification

The fixes ensure:
- ✅ Scripts can find algorithm files
- ✅ Results go to organized locations
- ✅ Metrics are properly tracked
- ✅ No conflicts with live experiments
- ✅ Scripts work from baselines root directory

All experiment scripts are now ready for production use with proper organization and no path conflicts!