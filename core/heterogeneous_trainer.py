"""
Heterogeneous Federated Trainer
Supports mixed client types with elastic and full YOLO models
"""
import copy
import json
import os
import random
import shutil
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import List, Dict, Optional

from ultralytics import YOLO

from .federated_core import FederatedConfig
from .data_loader import DataLoader
from .metrics_evaluator import MetricsEvaluator
from .elastic_models import ElasticYOLOModel, FingerprintComputer
from .aggregators import AggregatorStrategy
from .heterogeneous_aggregators import ClientTypeManager


class HeterogeneousFederatedTrainer:
    """Trainer supporting heterogeneous clients with elastic and full models"""
    
    def __init__(self, config: FederatedConfig):
        self.config = config
        self.data_loader = DataLoader(config)
        self.evaluator = MetricsEvaluator(config)
        
        # Heterogeneous FL components
        self.client_type_manager = ClientTypeManager(
            config.clients, 
            config.elastic_ratio,
            elastic_schedule=getattr(config, 'elastic_schedule', 'gradual'),
            warmup_rounds=getattr(config, 'warmup_rounds', 5)
        )
        self.fingerprint_computer = FingerprintComputer(config.fingerprint_dim, config.device)
        
        # Cache for reusable client models to avoid deepcopy overhead
        self.client_model_cache = {}
        
        # Track client sample counts for weighted aggregation
        self.client_sample_counts = {}
        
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
    
    def get_client_sample_count(self, client_id: int, client_yaml_path: str) -> int:
        """Get the number of training samples for a client"""
        if client_id in self.client_sample_counts:
            return self.client_sample_counts[client_id]
        
        try:
            import yaml
            with open(client_yaml_path, 'r') as f:
                data = yaml.safe_load(f)
                train_path = Path(data.get('path', '')) / 'train'
                
                # Count images in train directory
                if train_path.exists():
                    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
                    count = sum(1 for f in train_path.glob('*/*') if f.suffix.lower() in image_extensions)
                    self.client_sample_counts[client_id] = max(1, count)  # At least 1 to avoid zero weight
                    return self.client_sample_counts[client_id]
        except Exception as e:
            print(f"Warning: Could not count samples for client {client_id}: {e}")
        
        # Default to 100 if we can't determine sample count
        self.client_sample_counts[client_id] = 100
        return 100
    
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
        """Create appropriate model for client (elastic or full) with caching"""
        if self.client_type_manager.is_elastic_client(client_id):
            # Create elastic model
            if client_id not in self.client_model_cache:
                elastic_model = ElasticYOLOModel.create_elastic_model(
                    global_model, 
                    target_reduction=self.config.target_reduction
                )
                self.client_model_cache[client_id] = elastic_model
                print(f"  Created elastic model for client {client_id}")
            else:
                # Reuse cached model and update weights
                elastic_model = self.client_model_cache[client_id]
                elastic_model.model.load_state_dict(global_model.model.state_dict(), strict=False)
                print(f"  Reused elastic model for client {client_id}")
            return elastic_model
        else:
            # Use full model with caching
            if client_id not in self.client_model_cache:
                full_model = copy.deepcopy(global_model)
                self.client_model_cache[client_id] = full_model
                print(f"  Created full model for client {client_id}")
            else:
                # Reuse cached model and update weights
                full_model = self.client_model_cache[client_id]
                full_model.model.load_state_dict(global_model.model.state_dict())
                print(f"  Reused full model for client {client_id}")
            return full_model
    
    def train_one_client(self, client_id: int, round_index: int, global_model: YOLO,
                        client_yaml_path: str) -> Dict:
        """Train one client and return training results"""
        client_type = "elastic" if self.client_type_manager.is_elastic_client(client_id) else "full"
        print(f"Training client {client_id} ({client_type}) - round {round_index}")
        
        # Create client-specific model
        client_model = self.create_client_model(client_id, global_model)
        
        # Update pruning masks and sample NAS width for elastic models
        if self.client_type_manager.is_elastic_client(client_id) and hasattr(client_model, 'elastic_convs'):
            # Update pruning masks periodically (every 5 rounds)
            if round_index % 5 == 0:
                for elastic_conv in client_model.elastic_convs:
                    elastic_conv.update_pruning_mask()
            
            # Sample random NAS width for this training round
            for elastic_conv in client_model.elastic_convs:
                elastic_conv.sample_width()
        
        # Train the model with optimized dataloader settings
        run_name = f"client{client_id}_round{round_index}"
        
        # Optimize dataloader settings
        workers = 0  # Use 0 workers to avoid hanging issues
        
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
            workers=workers,
            amp=True,  # Enable automatic mixed precision
        )
        
        # Extract rigid parameters (ensure CPU consistency)
        if self.client_type_manager.is_elastic_client(client_id):
            rigid_params = ElasticYOLOModel.extract_rigid_params(client_model)
            # Ensure all params are on CPU
            rigid_params = {k: v.detach().float().cpu() for k, v in rigid_params.items()}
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
            # Save model weights directly using PyTorch
            client_model.save(str(temp_weights_path))
            trained_weights = temp_weights_path
        
        # Get sample count for this client (for weighted aggregation)
        sample_count = self.get_client_sample_count(client_id, client_yaml_path)
        
        return {
            'rigid_params': rigid_params,
            'fingerprint': fingerprint,
            'weight': sample_count,  # Use sample count for weighting
            'client_type': client_type,
            'client_id': client_id,
            'trained_weights': str(trained_weights),
            'sample_count': sample_count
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
            
            # Update client type assignments based on schedule
            self.client_type_manager.update_round(round_idx)
            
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
            
            # Aggregate parameters with alignment-aware weighting
            print(f"Aggregating parameters from {len(client_data)} clients via {type(aggregator).__name__}...")
            
            # Compute alignment weights based on fingerprint similarity
            if hasattr(aggregator, 'global_fingerprint'):
                for client in client_data:
                    # Compute cosine similarity between client and global fingerprint
                    client_fp = client['fingerprint']
                    global_fp = aggregator.global_fingerprint.to(client_fp.device)
                    
                    if global_fp.norm() > 0 and client_fp.norm() > 0:
                        cos_sim = F.cosine_similarity(client_fp.unsqueeze(0), global_fp.unsqueeze(0))
                        alignment_weight = torch.nn.functional.softplus(cos_sim * 2.0).item()  # Soft weighting
                    else:
                        alignment_weight = 1.0
                    
                    # Combine sample count weight with alignment weight
                    client['weight'] = client['weight'] * alignment_weight
                    print(f"  Client {client['client_id']}: samples={client['sample_count']}, alignment={alignment_weight:.3f}")
            
            # Perform aggregation
            aggregated_state = aggregator.aggregate(client_data, global_prev_state=global_model.model.state_dict())
            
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
        """Pre-warm dataset caches with guard to preserve disk caches"""
        try:
            resolved_cache = self.resolve_cache_option(self.config.cache)
            if resolved_cache is False:
                print("Cache disabled (--cache False); skipping pre-warm.")
                return

            # For RAM cache/True, allow cleanup; for disk, preserve caches
            if resolved_cache in {True, "ram"}:
                # Remove any pre-existing caches to avoid stale data
                try:
                    from glob import glob
                    for client_yaml_path in client_yaml_paths:
                        client_dir = client_yaml_path.parent
                        for cache_file in glob(str(client_dir / "**" / "*.cache"), recursive=True):
                            try:
                                os.remove(cache_file)
                            except Exception:
                                pass
                except Exception:
                    pass
            else:
                print("Disk cache enabled; preserving existing .cache files (no cleanup).")

            # Skip pre-warm entirely if every client already has a train cache
            def has_existing_train_cache(client_dir: Path) -> bool:
                try:
                    from glob import glob
                    train_specific = glob(str(client_dir / "**" / "train.cache"), recursive=True)
                    if train_specific:
                        return True
                    any_cache = glob(str(client_dir / "**" / "*.cache"), recursive=True)
                    return bool(any_cache)
                except Exception:
                    return False

            client_dirs = [p.parent for p in client_yaml_paths]
            if all(has_existing_train_cache(d) for d in client_dirs):
                print("All client train caches detected; skipping pre-warm.")
                return

            print("Pre-warming dataset caches...")
            warm_model = YOLO(self.config.weights)
            for client_idx, client_yaml_path in enumerate(client_yaml_paths):
                if has_existing_train_cache(client_yaml_path.parent):
                    continue
                print(f"Pre-warming client {client_idx + 1}/{len(client_yaml_paths)} cache...")
                try:
                    _ = warm_model.val(
                        data=str(client_yaml_path),
                        device=self.config.device,
                        batch=self.config.eval_batch,
                        imgsz=self.config.imgsz,
                        split="train",
                        cache=resolved_cache,
                        verbose=False,
                        save=False,
                        plots=False,
                    )
                except Exception as eval_err:
                    print(f"Warm-up cache failed: {eval_err}")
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