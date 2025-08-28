import argparse

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import FederatedConfig, FederatedTrainer
from core.aggregators import AggregatorStrategy
import torch
from typing import Dict, List, Optional


class FedProtoAggregator(AggregatorStrategy):
    """FedProto: Simulates prototype aggregation by regularizing later layers"""
    
    def __init__(self, proto_reg=0.1):
        self.proto_reg = proto_reg
        self.global_prototypes = None
    
    def aggregate(self, client_state_dicts: List[Dict[str, torch.Tensor]], 
                  global_prev_state: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        if not client_state_dicts:
            raise ValueError("No client state dicts provided for FedProto.")
        
        # Simple simulation: standard averaging with prototype-like regularization on classifier layers
        avg = {}
        keys = client_state_dicts[0].keys()
        
        # Identify classifier/head layers (typically contain 'head' or 'classifier' in name)
        classifier_keys = [k for k in keys if any(x in k.lower() for x in ['head', 'classifier', 'detect'])]
        
        for key in keys:
            tensors = [sd[key] for sd in client_state_dicts if key in sd]
            if not tensors:
                continue
            
            t0 = tensors[0]
            if not torch.is_floating_point(t0):
                avg[key] = t0
                continue
            
            stacked = torch.stack(tensors, dim=0)
            if key in classifier_keys and global_prev_state and key in global_prev_state:
                # Apply prototype-like regularization to classifier layers
                client_avg = torch.mean(stacked, dim=0)
                regularized = (1 - self.proto_reg) * client_avg + self.proto_reg * global_prev_state[key]
                avg[key] = regularized
            else:
                # Standard averaging for other layers
                avg[key] = torch.mean(stacked, dim=0)
        
        return avg


def main():
    parser = argparse.ArgumentParser(description="FedProto baseline for Ultralytics YOLO")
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
    parser.add_argument("--metrics-file", type=str, default="/home/zzz0054/geo-trax/baselines/runs/fedproto_metrics.csv")
    parser.add_argument("--eval-batch", type=int, default=8, help="Batch size for evaluation (must be > 0)")
    parser.add_argument("--cache", type=str, default="ram", help="Ultralytics dataloader cache: 'ram', 'disk', or 'False'")
    parser.add_argument("--splits-dir", type=str, default="/home/zzz0054/geo-trax/baselines/splits_cache", help="Directory to persist/reuse client splits")
    parser.add_argument("--reuse-splits", action="store_true", help="Reuse cached deterministic splits if available")
    parser.add_argument("--federated-clients-dir", type=str, default="", help="Root containing client_*/data.yaml shards; if set, bypass internal splitting")
    parser.add_argument("--save-models", action="store_true", help="Save model checkpoints after each local training round (default: False to save space)")
    
    args = parser.parse_args()
    
    config = FederatedConfig(**vars(args))
    trainer = FederatedTrainer(config)
    aggregator = FedProtoAggregator()
    
    trainer.train(aggregator)


if __name__ == "__main__":
    main()