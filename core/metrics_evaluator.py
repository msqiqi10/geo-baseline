import csv
import time
from pathlib import Path
from typing import Dict, List, Tuple

from ultralytics import YOLO


class MetricsEvaluator:
    def __init__(self, config):
        self.config = config
    
    def ensure_parent_dir(self, file_path: Path) -> None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
    
    def append_metrics_csv(self, csv_path: Path, header: List[str], row: Dict[str, object]) -> None:
        self.ensure_parent_dir(csv_path)
        file_exists = csv_path.exists()
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=header)
            if not file_exists:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in header})
    
    def evaluate_global(self, model: YOLO, dataset_yaml_path: str, split: str = "test"):
        start = time.time()
        metrics = model.val(
            data=dataset_yaml_path,
            device=self.config.device,
            batch=self.config.eval_batch,
            imgsz=self.config.imgsz,
            split=split,
            cache=self._resolve_cache_option(self.config.cache),
            verbose=False,
            save=False,
            plots=False,
        )
        elapsed = time.time() - start
        return metrics, elapsed
    
    def extract_metrics_from_results(self, results) -> Dict[str, float]:
        metrics = {}
        if results is None:
            return metrics
        
        if hasattr(results, "results_dict") and isinstance(results.results_dict, dict):
            rd = results.results_dict
            metric_mapping = {
                "metrics/precision(B)": "metrics/precision(B)",
                "metrics/recall(B)": "metrics/recall(B)", 
                "metrics/mAP50(B)": "metrics/mAP50(B)",
                "metrics/mAP50-95(B)": "metrics/mAP50-95(B)",
                "val/box_loss": "val/box_loss",
                "val/cls_loss": "val/cls_loss",
                "val/dfl_loss": "val/dfl_loss",
                "lr/pg0": "lr/pg0",
                "lr/pg1": "lr/pg1",
                "lr/pg2": "lr/pg2",
            }
            for key, mapped_key in metric_mapping.items():
                if key in rd:
                    try:
                        metrics[mapped_key] = float(rd[key])
                    except Exception:
                        metrics[mapped_key] = rd[key]
        elif hasattr(results, "box"):
            box = results.box
            try:
                if hasattr(box, "mp"):
                    metrics["metrics/precision(B)"] = float(box.mp)
                if hasattr(box, "mr"):
                    metrics["metrics/recall(B)"] = float(box.mr)
                if hasattr(box, "map50"):
                    metrics["metrics/mAP50(B)"] = float(box.map50)
                if hasattr(box, "map"):
                    metrics["metrics/mAP50-95(B)"] = float(box.map)
            except Exception:
                pass
        
        return metrics
    
    def get_csv_header(self) -> List[str]:
        return [
            "epoch",
            "time", 
            "train/box_loss",
            "train/cls_loss",
            "train/dfl_loss",
            "metrics/precision(B)",
            "metrics/recall(B)",
            "metrics/mAP50(B)",
            "metrics/mAP50-95(B)",
            "val/box_loss",
            "val/cls_loss", 
            "val/dfl_loss",
            "lr/pg0",
            "lr/pg1",
            "lr/pg2",
        ]
    
    def evaluate_federated_average(self, model: YOLO, client_yaml_paths: List[str], round_idx: int) -> Dict[str, object]:
        """Evaluate model on all client datasets and return averaged metrics"""
        header = self.get_csv_header()
        aggregated_row = {h: 0.0 for h in header}
        aggregated_row["epoch"] = round_idx
        total_elapsed = 0.0
        
        valid_evaluations = 0
        
        for client_idx, client_yaml_path in enumerate(client_yaml_paths):
            try:
                # Try test split first, fallback to val
                results, elapsed = None, 0.0
                for split in ["test", "val"]:
                    try:
                        results, elapsed = self.evaluate_global(model, client_yaml_path, split=split)
                        break
                    except Exception as e:
                        continue
                
                if results is None:
                    print(f"Warning: Could not evaluate client {client_idx}")
                    continue
                
                metrics = self.extract_metrics_from_results(results)
                total_elapsed += elapsed
                valid_evaluations += 1
                
                # Accumulate metrics
                for key, value in metrics.items():
                    if key in aggregated_row and isinstance(value, (int, float)):
                        aggregated_row[key] += value
                        
            except Exception as e:
                print(f"Error evaluating client {client_idx}: {e}")
                continue
        
        # Average the accumulated metrics
        if valid_evaluations > 0:
            for key in header:
                if key not in ["epoch", "time"] and isinstance(aggregated_row[key], (int, float)):
                    aggregated_row[key] /= valid_evaluations
            aggregated_row["time"] = total_elapsed / valid_evaluations
        
        # Log averaged metrics
        metrics_csv_path = Path(self.config.metrics_file)
        self.append_metrics_csv(metrics_csv_path, header, aggregated_row)
        
        print(
            f"Round {round_idx} averaged mAP50: {aggregated_row.get('metrics/mAP50(B)', 'NA')} "
            f"(mAP50-95: {aggregated_row.get('metrics/mAP50-95(B)', 'NA')}, "
            f"P: {aggregated_row.get('metrics/precision(B)', 'NA')}, R: {aggregated_row.get('metrics/recall(B)', 'NA')}) "
            f"over {valid_evaluations} clients"
        )
        
        return aggregated_row

    def evaluate_heterogeneous_clients(self, client_models_paths: List[str], client_yaml_paths: List[str], round_idx: int) -> Dict[str, object]:
        """Evaluate each client's model on their own dataset and return averaged metrics"""
        header = self.get_csv_header()
        aggregated_row = {h: 0.0 for h in header}
        aggregated_row["epoch"] = round_idx
        total_elapsed = 0.0
        
        valid_evaluations = 0
        
        for client_idx, (model_path, client_yaml_path) in enumerate(zip(client_models_paths, client_yaml_paths)):
            try:
                # Load client's specific model
                client_model = YOLO(model_path)
                
                # Try test split first, fallback to val
                results, elapsed = None, 0.0
                for split in ["test", "val"]:
                    try:
                        results, elapsed = self.evaluate_global(client_model, client_yaml_path, split=split)
                        break
                    except Exception as e:
                        continue
                
                if results is None:
                    print(f"Warning: Could not evaluate client {client_idx}")
                    continue
                
                metrics = self.extract_metrics_from_results(results)
                total_elapsed += elapsed
                valid_evaluations += 1
                
                # Accumulate metrics
                for key, value in metrics.items():
                    if key in aggregated_row and isinstance(value, (int, float)):
                        aggregated_row[key] += value
                        
            except Exception as e:
                print(f"Error evaluating client {client_idx}: {e}")
                continue
        
        # Average the accumulated metrics
        if valid_evaluations > 0:
            for key in header:
                if key not in ["epoch", "time"] and isinstance(aggregated_row[key], (int, float)):
                    aggregated_row[key] /= valid_evaluations
            aggregated_row["time"] = total_elapsed / valid_evaluations
        
        # Log averaged metrics
        metrics_csv_path = Path(self.config.metrics_file)
        self.append_metrics_csv(metrics_csv_path, header, aggregated_row)
        
        print(
            f"Round {round_idx} heterogeneous averaged mAP50: {aggregated_row.get('metrics/mAP50(B)', 'NA')} "
            f"(mAP50-95: {aggregated_row.get('metrics/mAP50-95(B)', 'NA')}, "
            f"P: {aggregated_row.get('metrics/precision(B)', 'NA')}, R: {aggregated_row.get('metrics/recall(B)', 'NA')}) "
            f"over {valid_evaluations} clients"
        )
        
        return aggregated_row

    def evaluate_and_log(self, model: YOLO, dataset_yaml_path: str, round_idx: int) -> Dict[str, object]:
        primary_split = "test"
        results, elapsed, used_split = None, float("nan"), primary_split
        
        for split in [primary_split, "val"]:
            try:
                res, t = self.evaluate_global(model, dataset_yaml_path, split=split)
                results, elapsed, used_split = res, t, split
                break
            except Exception as e:
                print(f"Evaluation error on split '{split}': {e}")
                continue
        
        header = self.get_csv_header()
        row = {h: "" for h in header}
        row["epoch"] = round_idx
        row["time"] = elapsed
        
        metrics = self.extract_metrics_from_results(results)
        row.update(metrics)
        
        metrics_csv_path = Path(self.config.metrics_file)
        self.append_metrics_csv(metrics_csv_path, header, row)
        
        print(
            f"Round {round_idx} {used_split} mAP50: {row.get('metrics/mAP50(B)', 'NA')} "
            f"(mAP50-95: {row.get('metrics/mAP50-95(B)', 'NA')}, "
            f"P: {row.get('metrics/precision(B)', 'NA')}, R: {row.get('metrics/recall(B)', 'NA')})"
        )
        
        return row

    def _resolve_cache_option(self, opt):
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