# Project Structure

```
baselines/
├── README.md                    # Main project documentation
├── PROJECT_STRUCTURE.md         # This file
├── .gitignore                   # Git ignore rules
├── CLAUDE.local.md              # Private Claude configuration
│
├── core/                        # Core framework modules
│   ├── __init__.py
│   ├── federated_core.py        # Configuration management
│   ├── data_loader.py           # Data loading utilities
│   ├── metrics_evaluator.py     # Metrics computation
│   ├── aggregators.py           # Basic aggregation strategies
│   ├── federated_trainer.py     # Homogeneous training framework
│   ├── elastic_models.py        # Elastic model components
│   ├── heterogeneous_aggregators.py # Heterogeneous aggregation
│   ├── heterogeneous_trainer.py # Heterogeneous training framework
│   └── addon_aggregators.py     # Extension algorithm aggregators
│
├── algorithms/                  # Algorithm implementations
│   ├── __init__.py
│   ├── fedavg_refactored.py     # Standard FedAvg
│   ├── fedprox_refactored.py    # Standard FedProx
│   ├── hetero_fedavg.py         # Heterogeneous FedAvg
│   ├── hierarchical3d_fedavg.py # Hierarchical 3D FL
│   ├── hyperflaw_fedavg.py      # Weather-aware FL
│   └── fedsto.py                # Semi-supervised detection FL
│
├── scripts/                     # Utility and execution scripts
│   ├── README.md
│   ├── monitor_algorithms.sh    # Status monitoring
│   ├── start_all_algorithms_tmux.sh # Start all in tmux
│   ├── stop_all_algorithms.sh   # Stop all algorithms
│   ├── restart_*.sh             # Individual restart scripts
│   └── experiments/             # Experiment execution scripts
│       ├── README.md
│       ├── run_fedavg_gpu0.sh   # FedAvg on GPU 0
│       ├── run_hetero_fedavg_gpu1.sh # HeteroFedAvg on GPU 1
│       ├── run_fedprox_gpu2.sh  # FedProx on GPU 2
│       └── run_*.sh             # Other experiment scripts
│
├── docs/                        # Documentation
│   ├── README.md
│   ├── ADDON_ALGORITHMS_SUMMARY.md
│   ├── CLEANUP_SUMMARY.md
│   ├── HETEROGENEOUS_FL_INTEGRATION.md
│   └── addon_baselines.md
│
├── results/                     # Training results (current)
│   ├── README.md
│   ├── runs_fedavg_gpu0/        # FedAvg results
│   ├── runs_hetero_fedavg_gpu1/ # HeteroFedAvg results
│   └── runs_fedprox_gpu2/       # FedProx results
│
├── archive/                     # Archived results
│
├── legacy/                      # Historical code
│   ├── fedavg_yolo_baseline.py
│   ├── fedprox_yolo_baseline.py
│   └── ...
│
└── tmp/                         # Temporary files (ignored by git)
```

## Key Features

- **Modular Design**: Clear separation of concerns
- **Git-Ready**: Comprehensive .gitignore for ML projects
- **Documentation**: Well-documented structure and usage
- **Scalable**: Easy to add new algorithms and experiments
- **Production-Ready**: Organized for deployment and collaboration

## Usage

See individual README files in each directory for specific usage instructions.
