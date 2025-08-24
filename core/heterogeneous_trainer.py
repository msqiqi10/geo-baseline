"""
Heterogeneous Federated Trainer
Supports mixed client types with elastic and full YOLO models
"""
import copy
import json
import random
import shutil
import torch
from pathlib import Path
from typing import List, Dict

from ultralytics import YOLO

from .federated_core import FederatedConfig
from .data_loader import DataLoader
from .metrics_evaluator import MetricsEvaluator
from .elastic_models import ElasticYOLOModel, FingerprintComputer
from .heterogeneous_aggregators import AggregatorStrategy, ClientTypeManager


class HeterogeneousFederatedTrainer:
    """Trainer supporting heterogeneous clients with elastic and full models"""
    
    def __init__(self, config: FederatedConfig):
        self.config = config
        self.data_loader = DataLoader(config)
        self.evaluator = MetricsEvaluator(config)
        
        # Heterogeneous FL components
        self.client_type_manager = ClientTypeManager(config.clients, config.elastic_ratio)
        self.fingerprint_computer = FingerprintComputer(config.fingerprint_dim, config.device)
        
        self._setup()
    
    def _setup(self):
        """Initialize trainer components"""
        self.set_global_seed(self.config.seed)
        
        self.project_dir = Path(self.config.project).resolve()
        self.tmp_dir = Path(self.config.tmp).resolve()
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        
        # Print client configuration
        summary = self.client_type_manager.get_client_type_summary()
        print(f"Heterogeneous Client Configuration:")
        print(f"  - Elastic clients ({100*self.config.target_reduction:.0f}% reduced params): {summary['elastic_count']}")
        print(f"  - Full clients (100% params): {summary['full_count']}")
        print(f"  - Elastic ratio: {self.config.elastic_ratio}")
    
    def set_global_seed(self, seed: int) -> None:
        """Set global random seed"""
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    def resolve_cache_option(self, opt):
        """Resolve cache option string to appropriate type"""
        if isinstance(opt, bool):
            return opt
        s = str(opt).strip().lower()
        if s in {"false", "0", "no", "none", "off"}:
            return False
        if s in {"true", "1", "yes", "on"}:
            return True
        if s in {"ram", "disk"}:
            return s
        return opt
    
    def create_client_model(self, client_id: int, global_model: YOLO) -> YOLO:
        """Create appropriate model for client (elastic or full)"""
        if self.client_type_manager.is_elastic_client(client_id):
            # Create elastic model
            elastic_model = ElasticYOLOModel.create_elastic_model(
                global_model, 
                target_reduction=self.config.target_reduction
            )
            print(f"  Created elastic model for client {client_id}")
            return elastic_model
        else:
            # Use full model
            full_model = copy.deepcopy(global_model)
            print(f"  Created full model for client {client_id}")
            return full_model
    
    def train_one_client(self, client_id: int, round_index: int, global_model: YOLO,
                        client_yaml_path: str) -> Dict:
        """Train one client and return training results"""
        client_type = "elastic" if self.client_type_manager.is_elastic_client(client_id) else "full"
        print(f"Training client {client_id} ({client_type}) - round {round_index}")
        
        # Create client-specific model
        client_model = self.create_client_model(client_id, global_model)
        
        # Train the model
        run_name = f"client{client_id}_round{round_index}"
        client_model.train(
            data=client_yaml_path,
            epochs=self.config.local_epochs,
            batch=self.config.batch,
            imgsz=self.config.imgsz,
            device=self.config.device,
            cache=self.resolve_cache_option(self.config.cache),
            project=str(self.project_dir),
            name=run_name,
            exist_ok=True,
            verbose=False,
            save=self.config.save_models,
            plots=False,
        )
        
        # Extract rigid parameters
        if self.client_type_manager.is_elastic_client(client_id):
            rigid_params = ElasticYOLOModel.extract_rigid_params(client_model)
        else:
            rigid_params = {k: v.detach().float().cpu() for k, v in client_model.model.state_dict().items()}
        
        # Compute fingerprint
        fingerprint = self.fingerprint_computer.compute_fingerprint(client_model, client_id)
        
        # Handle trained weights
        if self.config.save_models:
            weights_dir = self.project_dir / run_name / "weights"
            best_weights = weights_dir / "best.pt"
            last_weights = weights_dir / "last.pt"
            trained_weights = best_weights if best_weights.exists() else last_weights
        else:
            # Create temporary weights file for aggregation
            temp_weights_path = self.tmp_dir / f"{run_name}_hetero_temp.pt"
            temp_weights_path.parent.mkdir(parents=True, exist_ok=True)
            from core.weight_manager import WeightManager
            weight_manager = WeightManager()
            weight_manager.save_global_weights(client_model, temp_weights_path)
            trained_weights = temp_weights_path
        
        return {
            'rigid_params': rigid_params,
            'fingerprint': fingerprint,
            'weight': 1.0,  # Equal weighting for simplicity
            'client_type': client_type,
            'client_id': client_id,
            'trained_weights': str(trained_weights)
        }
    
    def train(self, aggregator: AggregatorStrategy):
        """Main heterogeneous federated training loop"""
        print("Arguments:")
        print(json.dumps(vars(self.config), indent=2, sort_keys=True, default=str))
        
        # Load client data
        client_yaml_paths = self.data_loader.load_training_data()
        
        # Initialize global model
        global_model = YOLO(self.config.weights)
        if self.config.save_models:
            global_weights_path = self.project_dir / "global_round0.pt"
            global_model.save(str(global_weights_path))
        else:
            # Use temporary file for global weights when not saving models
            global_weights_path = self.tmp_dir / "global_round0_hetero_temp.pt"
            global_weights_path.parent.mkdir(parents=True, exist_ok=True)
            global_model.save(str(global_weights_path))
        
        # Pre-warm caches
        self.pre_warm_caches(client_yaml_paths)
        
        # Main training loop
        for round_idx in range(1, self.config.rounds + 1):
            print(f"\n===== Heterogeneous Federated Round {round_idx}/{self.config.rounds} =====")
            
            # Train all clients
            client_data = []
            for client_idx, client_yaml_path in enumerate(client_yaml_paths):
                print(f"Training client {client_idx + 1}/{len(client_yaml_paths)} (round {round_idx})")
                
                try:
                    client_result = self.train_one_client(
                        client_id=client_idx,
                        round_index=round_idx,
                        global_model=global_model,
                        client_yaml_path=str(client_yaml_path),
                    )
                    client_data.append(client_result)
                except Exception as e:
                    print(f"Error training client {client_idx}: {e}")
                    continue
            
            if not client_data:
                print("No clients successfully trained in this round")
                continue
            
            # Aggregate parameters
            print(f"Aggregating parameters from {len(client_data)} clients via {type(aggregator).__name__}...")
            
            # Perform aggregation (HeterogeneousFedAvg only - no FedProx support)
            aggregated_state = aggregator.aggregate(client_data)
            
            # Update global model (skip if heterogeneous architectures have different shapes)
            with torch.no_grad():
                current_state = global_model.model.state_dict()
                updated_keys = 0
                for key in aggregated_state:
                    if key in current_state:
                        # Check shape compatibility before updating
                        if current_state[key].shape == aggregated_state[key].shape:
                            current_state[key] = aggregated_state[key]
                            updated_keys += 1
                        else:
                            print(f"Skipping {key} due to shape mismatch: {current_state[key].shape} vs {aggregated_state[key].shape}")
                
                if updated_keys > 0:
                    global_model.model.load_state_dict(current_state)
                    print(f"Updated {updated_keys} parameters in global model")
            
            # Save global model (for compatibility, but not used in heterogeneous evaluation)
            if self.config.save_models:
                global_weights_path = self.project_dir / f"global_round{round_idx}.pt"
                global_model.save(str(global_weights_path))
                print(f"Saved global weights: {global_weights_path}")
            else:
                print("Skipping global model save (--save-models not specified)")
                # Update temp path for next round
                global_weights_path = self.tmp_dir / f"global_round{round_idx}_hetero_temp.pt"
                global_model.save(str(global_weights_path))
            
            # Heterogeneous evaluation: evaluate each client's model on their own data
            client_model_paths = [client_result['trained_weights'] for client_result in client_data]
            client_yaml_strs = [str(p) for p in client_yaml_paths[:len(client_data)]]  # Match length to successful clients
            self.evaluator.evaluate_heterogeneous_clients(client_model_paths, client_yaml_strs, round_idx)
        
        self._cleanup()
        print("\nHeterogeneous federated training completed.")
    
    def pre_warm_caches(self, client_yaml_paths: List[Path]):
        """Pre-warm dataset caches"""
        try:
            print("Pre-warming dataset caches...")
            warm_model = YOLO(self.config.weights)
            
            # Warm caches for all client datasets
            for client_idx, client_yaml_path in enumerate(client_yaml_paths):
                print(f"Pre-warming client {client_idx + 1}/{len(client_yaml_paths)} cache...")
                for split in ["train", "val", "test"]:
                    try:
                        _ = warm_model.val(
                            data=str(client_yaml_path),
                            device=self.config.device,
                            batch=self.config.eval_batch,
                            imgsz=self.config.imgsz,
                            split=split,
                            verbose=False,
                            save=False,
                            plots=False,
                        )
                    except Exception as eval_err:
                        print(f"Warm-up eval on split '{split}' failed: {eval_err}")
            print("Cache warm-up completed.")
        except Exception as e:
            print(f"Cache warm-up failed (continuing without): {e}")
    
    def _cleanup(self):
        """Clean up temporary files"""
        if not self.config.keep_tmp:
            try:
                shutil.rmtree(self.tmp_dir)
            except Exception:
                pass