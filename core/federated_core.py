from dataclasses import dataclass
from typing import Dict, List, Optional
from pathlib import Path


@dataclass
class FederatedConfig:
    data: str
    weights: str
    clients: int = 3
    rounds: int = 1
    local_epochs: int = 1
    batch: int = -1
    imgsz: int = 640
    device: str = "auto"
    project: str = "runs"
    tmp: str = "tmp"
    seed: int = 42
    keep_tmp: bool = False
    metrics_file: str = "federated_metrics.csv"
    eval_batch: int = 8
    cache: str = "ram"
    splits_dir: str = "splits_cache"
    reuse_splits: bool = False
    federated_clients_dir: str = ""
    save_models: bool = False
    
    # Heterogeneous FL parameters
    heterogeneous: bool = False
    elastic_ratio: float = 0.6
    target_reduction: float = 0.3
    fingerprint_dim: int = 256
    lambda_fp: float = 0.1
    elastic_schedule: str = 'gradual'  # 'fixed', 'gradual', 'adaptive'
    warmup_rounds: int = 5
    server_optimizer: str = 'fedadam'  # 'none', 'fedadam', 'fedyogi'
    server_lr: float = 0.01
    
    # FedProx parameters
    mu: float = 0.01
    
    # Addon algorithm parameters
    hierarchy_levels: int = 3
    weather_conditions: List[str] = None
    stage1_rounds: int = 1
    orthogonal_weight: float = 0.01
    
    def __post_init__(self):
        if self.device == "auto":
            import torch
            self.device = "0" if torch.cuda.is_available() else "cpu"
        
        if self.eval_batch <= 0:
            self.eval_batch = self.batch if self.batch > 0 else 8
            
        if self.weather_conditions is None:
            self.weather_conditions = ["clear", "rain"]