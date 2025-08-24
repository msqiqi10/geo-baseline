import argparse
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import Hierarchical3DFedAvgAggregator, FederatedConfig, FederatedTrainer


def main():
    parser = argparse.ArgumentParser(description="Hierarchical 3D FedAvg - Paper 1 Minimal Reproduction")
    parser.add_argument("--data", type=str, default="/home/zzz0054/geo-trax/yolo/training/datasets/test_100/data.yaml")
    parser.add_argument("--weights", type=str, default="/home/zzz0054/geo-trax/models/yolo11l.pt")
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or CUDA index like '0'")
    parser.add_argument("--project", type=str, default="/home/zzz0054/geo-trax/baselines/runs_addon")
    parser.add_argument("--tmp", type=str, default="/home/zzz0054/geo-trax/baselines/tmp")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-tmp", action="store_true")
    parser.add_argument("--metrics-file", type=str, default="/home/zzz0054/geo-trax/baselines/runs_addon/hierarchical3d_metrics.csv")
    parser.add_argument("--eval-batch", type=int, default=4, help="Batch size for evaluation")
    parser.add_argument("--cache", type=str, default="ram", help="Ultralytics dataloader cache")
    parser.add_argument("--splits-dir", type=str, default="/home/zzz0054/geo-trax/baselines/splits_cache")
    parser.add_argument("--reuse-splits", action="store_true")
    parser.add_argument("--federated-clients-dir", type=str, default="", help="Pre-partitioned client data")
    parser.add_argument("--save-models", action="store_true", help="Save model checkpoints after each local training round (default: False to save space)")
    
    # Hierarchical 3D specific parameters
    parser.add_argument("--hierarchy-levels", type=int, default=2, help="Number of hierarchy levels (RSU/UAV/HAP)")
    
    args = parser.parse_args()
    
    config = FederatedConfig(**vars(args))
    trainer = FederatedTrainer(config)
    aggregator = Hierarchical3DFedAvgAggregator(hierarchy_levels=args.hierarchy_levels)
    
    print(f"Running Hierarchical 3D FedAvg with {args.hierarchy_levels} hierarchy levels")
    trainer.train(aggregator)


if __name__ == "__main__":
    main()