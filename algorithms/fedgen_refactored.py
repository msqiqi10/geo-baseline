import argparse

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import FederatedConfig, FederatedTrainer
from core.aggregators import AggregatorStrategy
import torch
from typing import Dict, List, Optional


class FedGenAggregator(AggregatorStrategy):
    """FedGen: Simulates synthetic feature generation by adding noise regularization"""
    
    def __init__(self, noise_scale=0.01, generator_reg=0.1):
        self.noise_scale = noise_scale
        self.generator_reg = generator_reg
    
    def aggregate(self, client_state_dicts: List[Dict[str, torch.Tensor]], 
                  global_prev_state: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        if not client_state_dicts:
            raise ValueError("No client state dicts provided for FedGen.")
        
        # Simple simulation: add synthetic noise to feature extraction layers
        avg = {}
        keys = client_state_dicts[0].keys()
        
        # Identify feature extraction layers (backbone/encoder layers)
        feature_keys = [k for k in keys if any(x in k.lower() for x in ['backbone', 'conv', 'layer', 'block']) 
                       and not any(x in k.lower() for x in ['head', 'classifier', 'detect'])]
        
        for key in keys:
            tensors = [sd[key] for sd in client_state_dicts if key in sd]
            if not tensors:
                continue
            
            t0 = tensors[0]
            if not torch.is_floating_point(t0):
                avg[key] = t0
                continue
            
            stacked = torch.stack(tensors, dim=0)
            client_avg = torch.mean(stacked, dim=0)
            
            if key in feature_keys:
                # Simulate synthetic feature generation by adding controlled noise
                noise = torch.randn_like(client_avg) * self.noise_scale
                synthetic_augmented = client_avg + noise
                
                if global_prev_state and key in global_prev_state:
                    # Regularize with global knowledge (generator ensemble effect)
                    regularized = (1 - self.generator_reg) * synthetic_augmented + \
                                self.generator_reg * global_prev_state[key]
                    avg[key] = regularized
                else:
                    avg[key] = synthetic_augmented
            else:
                # Standard averaging for non-feature layers
                avg[key] = client_avg
        
        return avg


def main():
    parser = argparse.ArgumentParser(description="FedGen baseline for Ultralytics YOLO")
    parser.add_argument("--data", type=str, default="")
    parser.add_argument("--weights", type=str, default="/home/zzz0054/geo-trax/models/yolo11l.pt")
    parser.add_argument("--clients", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=-1)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="7", help="'auto', 'cpu', or CUDA index like '0'")
    parser.add_argument("--project", type=str, default="/home/zzz0054/geo-trax/baselines/runs")
    parser.add_argument("--tmp", type=str, default="/home/zzz0054/geo-trax/baselines/tmp")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-tmp", action="store_true")
    parser.add_argument("--metrics-file", type=str, default="/home/zzz0054/geo-trax/baselines/runs/fedgen_metrics.csv")
    parser.add_argument("--eval-batch", type=int, default=8, help="Batch size for evaluation (must be > 0)")
    parser.add_argument("--cache", type=str, default="ram", help="Ultralytics dataloader cache: 'ram', 'disk', or 'False'")
    parser.add_argument("--splits-dir", type=str, default="/home/zzz0054/geo-trax/baselines/splits_cache", help="Directory to persist/reuse client splits")
    parser.add_argument("--reuse-splits", action="store_true", help="Reuse cached deterministic splits if available")
    parser.add_argument("--federated-clients-dir", type=str, default="", help="Root containing client_*/data.yaml shards; if set, bypass internal splitting")
    parser.add_argument("--save-models", action="store_true", help="Save model checkpoints after each local training round (default: False to save space)")
    
    args = parser.parse_args()
    
    config = FederatedConfig(**vars(args))
    trainer = FederatedTrainer(config)
    aggregator = FedGenAggregator()
    
    trainer.train(aggregator)


if __name__ == "__main__":
    main()