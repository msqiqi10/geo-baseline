import argparse
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import HeterogeneousFedAvgAggregator, FederatedConfig, HeterogeneousFederatedTrainer


def main():
    parser = argparse.ArgumentParser(description="Heterogeneous FedAvg with Elastic YOLO Models")
    parser.add_argument("--data", type=str, default="/home/zzz0054/geo-trax/yolo/training/datasets/test_100/data.yaml")
    parser.add_argument("--weights", type=str, default="/home/zzz0054/geo-trax/models/yolo11l.pt")
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or CUDA index like '0'")
    parser.add_argument("--project", type=str, default="/home/zzz0054/geo-trax/baselines/runs_hetero")
    parser.add_argument("--tmp", type=str, default="/home/zzz0054/geo-trax/baselines/tmp")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-tmp", action="store_true")
    parser.add_argument("--metrics-file", type=str, default="/home/zzz0054/geo-trax/baselines/runs_hetero/hetero_fedavg_metrics.csv")
    parser.add_argument("--eval-batch", type=int, default=4, help="Batch size for evaluation")
    parser.add_argument("--cache", type=str, default="ram", help="Ultralytics dataloader cache")
    parser.add_argument("--splits-dir", type=str, default="/home/zzz0054/geo-trax/baselines/splits_cache")
    parser.add_argument("--reuse-splits", action="store_true")
    parser.add_argument("--federated-clients-dir", type=str, default="", help="Pre-partitioned client data")
    parser.add_argument("--save-models", action="store_true", help="Save model checkpoints after each local training round (default: False to save space)")
    
    # Heterogeneous FL specific parameters
    parser.add_argument("--elastic-ratio", type=float, default=0.6, help="Ratio of elastic clients (0.0-1.0)")
    parser.add_argument("--target-reduction", type=float, default=0.3, help="Target parameter reduction for elastic models")
    parser.add_argument("--fingerprint-dim", type=int, default=256, help="Fingerprint dimension for alignment")
    parser.add_argument("--lambda-fp", type=float, default=0.1, help="Fingerprint regularization weight")
    parser.add_argument("--elastic-schedule", type=str, default="gradual", 
                       choices=['fixed', 'gradual', 'adaptive'], help="Elastic client scheduling strategy")
    parser.add_argument("--warmup-rounds", type=int, default=5, help="Warmup rounds for gradual schedule")
    
    # Server-side optimizer parameters
    parser.add_argument("--server-optimizer", type=str, default="fedadam", 
                       choices=['none', 'fedadam', 'fedyogi'], help="Server-side optimizer")
    parser.add_argument("--server-lr", type=float, default=0.01, help="Server learning rate for FedOpt")
    
    args = parser.parse_args()
    
    # Enable heterogeneous mode
    config = FederatedConfig(**vars(args))
    config.heterogeneous = True
    
    # Create heterogeneous trainer and aggregator
    trainer = HeterogeneousFederatedTrainer(config)
    aggregator = HeterogeneousFedAvgAggregator(
        fingerprint_dim=args.fingerprint_dim,
        lambda_fp=args.lambda_fp,
        server_optimizer=args.server_optimizer,
        server_lr=args.server_lr
    )
    
    trainer.train(aggregator)


if __name__ == "__main__":
    main()