from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import torch
from ultralytics import YOLO


class AggregatorStrategy(ABC):
    @abstractmethod
    def aggregate(self, client_state_dicts: List[Dict[str, torch.Tensor]], 
                  global_prev_state: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        pass


class FedAvgAggregator(AggregatorStrategy):
    def aggregate(self, client_state_dicts: List[Dict[str, torch.Tensor]], 
                  global_prev_state: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        if not client_state_dicts:
            raise ValueError("No client state dicts provided for FedAvg.")
        
        avg = {}
        keys = client_state_dicts[0].keys()
        for key in keys:
            tensors = [sd[key] for sd in client_state_dicts if key in sd]
            if not tensors:
                continue
            
            t0 = tensors[0]
            if not torch.is_floating_point(t0):
                avg[key] = t0
                continue
            
            stacked = torch.stack(tensors, dim=0)
            avg[key] = torch.mean(stacked, dim=0)
        
        return avg


class FedProxAggregator(AggregatorStrategy):
    def __init__(self, mu: float):
        self.mu = mu
    
    def aggregate(self, client_state_dicts: List[Dict[str, torch.Tensor]], 
                  global_prev_state: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        if not client_state_dicts:
            raise ValueError("No client state dicts provided for FedProx.")
        
        if global_prev_state is None:
            raise ValueError("FedProx requires global_prev_state for proximal regularization.")
        
        num_clients = len(client_state_dicts)
        avg = {}
        
        keys = set(global_prev_state.keys())
        for sd in client_state_dicts:
            keys.update(sd.keys())
        
        for key in keys:
            tensors = [sd[key] for sd in client_state_dicts if key in sd]
            if not tensors:
                if key in global_prev_state:
                    avg[key] = global_prev_state[key]
                continue
            
            t0 = tensors[0]
            if not torch.is_floating_point(t0):
                avg[key] = t0
                continue
            
            stacked = torch.stack(tensors, dim=0)
            sum_clients = torch.sum(stacked, dim=0)
            
            include_mu = (
                key in global_prev_state
                and torch.is_floating_point(global_prev_state[key])
                and tuple(global_prev_state[key].shape) == tuple(sum_clients.shape)
            )
            
            if include_mu:
                weighted = sum_clients + (self.mu * global_prev_state[key])
                denom = float(len(tensors)) + float(self.mu)
            else:
                weighted = sum_clients
                denom = float(len(tensors))
            
            avg[key] = weighted / max(denom, 1.0)
        
        return avg


class ModelWeightManager:
    @staticmethod
    def load_model_state_dict(weights_path: str) -> Dict[str, torch.Tensor]:
        model = YOLO(weights_path)
        return {k: v.detach().float().cpu() for k, v in model.model.state_dict().items()}
    
    @staticmethod
    def save_global_weights(yolo_model: YOLO, out_path) -> None:
        from pathlib import Path
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        yolo_model.save(str(out_path))
    
    @staticmethod
    def load_aggregated_weights(template_model_path: str, aggregated_state: Dict[str, torch.Tensor]) -> YOLO:
        global_model = YOLO(template_model_path)
        missing, unexpected = global_model.model.load_state_dict(aggregated_state, strict=False)
        if missing:
            print(f"Warning: missing keys when loading aggregated state: {len(missing)}")
        if unexpected:
            print(f"Warning: unexpected keys when loading aggregated state: {len(unexpected)}")
        return global_model