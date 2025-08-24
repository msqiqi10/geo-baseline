import argparse
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import FedSTOAggregator, FederatedConfig, FederatedTrainer


def main():
    parser = argparse.ArgumentParser(description="FedSTO - Paper 3 Minimal Reproduction")
    parser.add_argument("--data", type=str, default="/home/zzz0054/geo-trax/yolo/training/datasets/test_100/data.yaml")
    parser.add_argument("--weights", type=str, default="/home/zzz0054/geo-trax/models/yolo11l.pt")
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or CUDA index like '0'")
    parser.add_argument("--project", type=str, default="/home/zzz0054/geo-trax/baselines/runs_addon")
    parser.add_argument("--tmp", type=str, default="/home/zzz0054/geo-trax/baselines/tmp")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-tmp", action="store_true")
    parser.add_argument("--metrics-file", type=str, default="/home/zzz0054/geo-trax/baselines/runs_addon/fedsto_metrics.csv")
    parser.add_argument("--eval-batch", type=int, default=4, help="Batch size for evaluation")
    parser.add_argument("--cache", type=str, default="ram", help="Ultralytics dataloader cache")
    parser.add_argument("--splits-dir", type=str, default="/home/zzz0054/geo-trax/baselines/splits_cache")
    parser.add_argument("--reuse-splits", action="store_true")
    parser.add_argument("--federated-clients-dir", type=str, default="", help="Pre-partitioned client data")
    parser.add_argument("--save-models", action="store_true", help="Save model checkpoints after each local training round (default: False to save space)")
    
    # FedSTO specific parameters
    parser.add_argument("--stage1-rounds", type=int, default=3, help="Number of rounds for Stage 1 (selective training)")
    parser.add_argument("--orthogonal-weight", type=float, default=0.01, help="Orthogonal regularization weight")
    
    args = parser.parse_args()
    
    config = FederatedConfig(**vars(args))
    
    print("="*60)
    print("FedSTO Two-Stage Training")
    print(f"Stage 1 (Selective): {args.stage1_rounds} rounds")
    print(f"Stage 2 (Full + Orthogonal): {args.rounds - args.stage1_rounds} rounds")
    print("="*60)
    
    # Stage 1: Selective Training (backbone only)
    print("\n🎯 STAGE 1: Selective Training (Backbone Only)")
    trainer = FederatedTrainer(config)
    stage1_aggregator = FedSTOAggregator(stage=1, orthogonal_weight=args.orthogonal_weight)
    
    # Modify config for stage 1
    config.rounds = args.stage1_rounds
    config.metrics_file = config.metrics_file.replace('.csv', '_stage1.csv')
    trainer.train(stage1_aggregator)
    
    # Stage 2: Full Training with Orthogonal Enhancement
    print("\n🚀 STAGE 2: Full Training with Orthogonal Enhancement")
    
    # Update config for stage 2
    config.rounds = args.rounds - args.stage1_rounds
    config.metrics_file = args.metrics_file.replace('.csv', '_stage2.csv')
    
    # Use the final model from stage 1 as starting point for stage 2
    stage1_final_model = f"{config.project}/global_round{args.stage1_rounds}.pt"
    if os.path.exists(stage1_final_model):
        config.weights = stage1_final_model
        print(f"Starting Stage 2 from: {stage1_final_model}")
    
    trainer = FederatedTrainer(config)
    stage2_aggregator = FedSTOAggregator(stage=2, orthogonal_weight=args.orthogonal_weight)
    trainer.train(stage2_aggregator)
    
    print("\n✅ FedSTO Two-Stage Training Completed!")


if __name__ == "__main__":
    main()