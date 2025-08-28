import glob
import json
import os
import random
import shutil
from pathlib import Path
from typing import List

import torch
from ultralytics import YOLO

from .aggregators import AggregatorStrategy, ModelWeightManager
from .data_loader import DataLoader
from .federated_core import FederatedConfig
from .metrics_evaluator import MetricsEvaluator


class FederatedTrainer:
    def __init__(self, config: FederatedConfig):
        self.config = config
        self.data_loader = DataLoader(config)
        self.evaluator = MetricsEvaluator(config)
        self.weight_manager = ModelWeightManager()
        
        self._setup()
    
    def _setup(self):
        self.set_global_seed(self.config.seed)
        
        self.project_dir = Path(self.config.project).resolve()
        self.tmp_dir = Path(self.config.tmp).resolve()
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
    
    def set_global_seed(self, seed: int) -> None:
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    def resolve_cache_option(self, opt):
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
    
    def find_weights_after_train(self, project: str, name: str):
        run_dir = Path(project) / name / "weights"
        last_pt = run_dir / "last.pt"
        best_pt = run_dir / "best.pt"
        return best_pt if best_pt.exists() else last_pt
    
    def train_one_client(self, client_index: int, round_index: int, starting_weights_path: str, 
                        client_yaml_path: str) -> Path:
        run_name = f"client{client_index}_round{round_index}"
        model = YOLO(starting_weights_path)
        model.train(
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
        
        if self.config.save_models:
            return self.find_weights_after_train(str(self.project_dir), run_name)
        else:
            # If not saving models, create a temporary weights file just for aggregation
            temp_weights_path = self.tmp_dir / f"{run_name}_temp.pt"
            temp_weights_path.parent.mkdir(parents=True, exist_ok=True)
            self.weight_manager.save_global_weights(model, temp_weights_path)
            return temp_weights_path
    
    def clear_old_caches(self, client_yaml_paths: List[Path]):
        """Clear existing cache files to force regeneration"""
        try:
            print("Clearing old cache files...")
            for client_yaml_path in client_yaml_paths:
                # Get the directory containing the data.yaml file
                client_dir = client_yaml_path.parent
                # Find all .cache files in the client directory structure
                cache_files = glob.glob(str(client_dir / "**" / "*.cache"), recursive=True)
                for cache_file in cache_files:
                    try:
                        os.remove(cache_file)
                        print(f"Removed cache: {cache_file}")
                    except Exception as e:
                        print(f"Warning: Could not remove cache {cache_file}: {e}")
            print("Cache cleanup completed.")
        except Exception as e:
            print(f"Cache cleanup failed (continuing): {e}")
    
    def pre_warm_caches(self, client_yaml_paths: List[Path]):
        try:
            resolved_cache = self.resolve_cache_option(self.config.cache)
            if resolved_cache is False:
                print("Cache disabled (--cache False); skipping pre-warm.")
                return
            
            # When using RAM cache or boolean True, clear old caches first (avoid stale/corrupt)
            if resolved_cache in {True, "ram"}:
                self.clear_old_caches(client_yaml_paths)
            else:
                print("Disk cache enabled; preserving existing .cache files (no cleanup).")

            # If all clients already have a train cache present, skip pre-warm completely
            def has_existing_train_cache(client_dir: Path) -> bool:
                try:
                    train_specific = glob.glob(str(client_dir / "**" / "train.cache"), recursive=True)
                    if train_specific:
                        return True
                    any_cache = glob.glob(str(client_dir / "**" / "*.cache"), recursive=True)
                    return bool(any_cache)
                except Exception:
                    return False

            client_dirs = [p.parent for p in client_yaml_paths]
            clients_with_cache = [has_existing_train_cache(d) for d in client_dirs]
            if all(clients_with_cache):
                print("All client train caches detected; skipping pre-warm.")
                return

            print("Pre-warming dataset caches via evaluation (no training)...")
            warm_model = YOLO(self.config.weights)
            
            # Only warm train split - YOLO will auto-build other caches when needed
            for client_idx, client_yaml_path in enumerate(client_yaml_paths):
                if client_idx < len(clients_with_cache) and clients_with_cache[client_idx]:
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
    
    def train(self, aggregator: AggregatorStrategy):
        print("Arguments:")
        print(json.dumps(vars(self.config), indent=2, sort_keys=True, default=str))
        
        client_yaml_paths = self.data_loader.load_training_data()
        
        global_model = YOLO(self.config.weights)
        if self.config.save_models:
            global_weights_path = self.project_dir / "global_round0.pt"
            self.weight_manager.save_global_weights(global_model, global_weights_path)
        else:
            # Use temporary file for global weights when not saving models
            global_weights_path = self.tmp_dir / "global_round0_temp.pt"
            global_weights_path.parent.mkdir(parents=True, exist_ok=True)
            self.weight_manager.save_global_weights(global_model, global_weights_path)
        
        self.pre_warm_caches(client_yaml_paths)
        
        for round_idx in range(1, self.config.rounds + 1):
            print(f"\n===== Federated Round {round_idx}/{self.config.rounds} =====")
            
            client_weights_paths = []
            for client_idx, client_yaml_path in enumerate(client_yaml_paths):
                print(f"Training client {client_idx + 1}/{len(client_yaml_paths)} (round {round_idx})")
                client_weights = self.train_one_client(
                    client_index=client_idx,
                    round_index=round_idx,
                    starting_weights_path=str(global_weights_path),
                    client_yaml_path=str(client_yaml_path),
                )
                client_weights_paths.append(str(client_weights))
            
            print(f"Aggregating client weights via {type(aggregator).__name__}...")
            client_state_dicts = [self.weight_manager.load_model_state_dict(p) for p in client_weights_paths]
            
            global_prev_state = None
            if hasattr(aggregator, 'mu'):
                global_prev_state = self.weight_manager.load_model_state_dict(str(global_weights_path))
            
            aggregated_state = aggregator.aggregate(client_state_dicts, global_prev_state)
            
            template_model_path = client_weights_paths[0]
            global_model = self.weight_manager.load_aggregated_weights(template_model_path, aggregated_state)
            
            if self.config.save_models:
                global_weights_path = self.project_dir / f"global_round{round_idx}.pt"
                self.weight_manager.save_global_weights(global_model, global_weights_path)
                print(f"Saved global weights: {global_weights_path}")
                eval_model = YOLO(str(global_weights_path))
            else:
                print("Skipping model save (--save-models not specified)")
                # Update temp path for next round
                global_weights_path = self.tmp_dir / f"global_round{round_idx}_temp.pt"
                self.weight_manager.save_global_weights(global_model, global_weights_path)
                eval_model = global_model
            
            # Use federated evaluation across all client datasets
            self.evaluator.evaluate_federated_average(eval_model, [str(p) for p in client_yaml_paths], round_idx)
        
        self._cleanup()
        print("\nFederated training completed.")
    
    def _cleanup(self):
        if not self.config.keep_tmp:
            try:
                shutil.rmtree(self.tmp_dir)
            except Exception:
                pass