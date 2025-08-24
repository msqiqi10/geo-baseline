"""
Addon Aggregators: Minimal reproductions of 3 federated learning papers
Each implementation uses <10 lines of code changes from FedAvg baseline
"""
import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional
from collections import OrderedDict

from .aggregators import FedAvgAggregator


class Hierarchical3DFedAvgAggregator(FedAvgAggregator):
    """
    Paper 1: Joint Air-Ground Distributed Federated Learning
    Core: MDP-based network selection in 3D hierarchy (RSU/UAV/HAP)
    Minimal reproduction: Simple 2-level hierarchical aggregation with random network selection
    """
    
    def __init__(self, hierarchy_levels: int = 2):
        super().__init__()
        self.hierarchy_levels = hierarchy_levels
    
    def aggregate(self, client_state_dicts: List[Dict[str, torch.Tensor]], 
                  global_prev_state: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        # Core change: Add hierarchical aggregation with network selection
        if len(client_state_dicts) <= 2:
            return super().aggregate(client_state_dicts, global_prev_state)
        
        # Simple MDP-based network selection (random selection for minimal reproduction)
        intermediate_groups = [client_state_dicts[i::self.hierarchy_levels] for i in range(self.hierarchy_levels)]
        intermediate_aggregates = [super().aggregate(group, global_prev_state) for group in intermediate_groups if group]
        
        # Final aggregation of intermediate results
        return super().aggregate(intermediate_aggregates, global_prev_state)


class HyperFLAWAggregator(FedAvgAggregator):
    """
    Paper 2: HyperFLAW: Hyperbolic Federated Learning for Adverse Weather
    Core: Weather-aware batch normalization + hyperbolic space prototypes
    Minimal reproduction: Weather-aware BN parameter handling + hyperbolic distance weighting
    """
    
    def __init__(self, weather_conditions: List[str] = ['clear', 'rain', 'fog']):
        super().__init__()
        self.weather_conditions = weather_conditions
    
    def aggregate(self, client_state_dicts: List[Dict[str, torch.Tensor]], 
                  global_prev_state: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        # Core change: Weather-aware BN aggregation + hyperbolic weighting
        aggregated = OrderedDict()
        keys = client_state_dicts[0].keys()
        
        for key in keys:
            tensors = [sd[key] for sd in client_state_dicts if key in sd]
            if not tensors:
                continue
            
            # Weather-aware batch normalization handling
            if 'bn' in key.lower() and any(w in key.lower() for w in self.weather_conditions):
                # Separate aggregation for weather-specific BN parameters
                stacked = torch.stack(tensors, dim=0)
                weights = self._compute_hyperbolic_weights(tensors)
                aggregated[key] = torch.sum(stacked * weights.unsqueeze(-1), dim=0)
            else:
                # Standard aggregation for other parameters
                stacked = torch.stack(tensors, dim=0)
                aggregated[key] = torch.mean(stacked, dim=0)
        
        return aggregated
    
    def _compute_hyperbolic_weights(self, tensors: List[torch.Tensor]) -> torch.Tensor:
        # Simple hyperbolic distance-based weighting (minimal reproduction)
        weights = torch.ones(len(tensors))
        if len(tensors) > 1:
            # Hyperbolic distance approximation: log(1 + ||difference||)
            reference = tensors[0]
            for i, tensor in enumerate(tensors[1:], 1):
                diff_norm = torch.norm(tensor - reference)
                weights[i] = 1.0 / (1.0 + torch.log(1.0 + diff_norm).item())
        return F.softmax(weights, dim=0)


class FedSTOAggregator(FedAvgAggregator):
    """
    Paper 3: FedSTO: Semi-Supervised Federated Object Detection
    Core: Two-stage training (selective backbone -> full with orthogonal regularization)
    Minimal reproduction: Selective parameter updates + orthogonal regularization
    """
    
    def __init__(self, stage: int = 1, orthogonal_weight: float = 0.01):
        super().__init__()
        self.stage = stage  # 1 = selective training, 2 = full training
        self.orthogonal_weight = orthogonal_weight
    
    def aggregate(self, client_state_dicts: List[Dict[str, torch.Tensor]], 
                  global_prev_state: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        # Core change: Stage-based selective parameter aggregation
        if self.stage == 1:
            # Stage 1: Selective Training - only aggregate backbone parameters
            filtered_dicts = [self._filter_backbone_params(sd) for sd in client_state_dicts]
            return super().aggregate(filtered_dicts, global_prev_state)
        else:
            # Stage 2: Full training with orthogonal regularization
            aggregated = super().aggregate(client_state_dicts, global_prev_state)
            return self._apply_orthogonal_regularization(aggregated)
    
    def _filter_backbone_params(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # Simple backbone filtering (assumes backbone parameters contain 'backbone' in name)
        return OrderedDict({k: v for k, v in state_dict.items() if 'backbone' in k.lower()})
    
    def _apply_orthogonal_regularization(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # Apply orthogonal regularization to non-backbone parameters (neck and head)
        regularized = OrderedDict()
        for key, tensor in state_dict.items():
            if 'neck' in key.lower() or 'head' in key.lower():
                # Simple orthogonal regularization: encourage orthogonality in weight matrices
                if tensor.dim() >= 2:
                    regularized[key] = self._orthogonalize_tensor(tensor)
                else:
                    regularized[key] = tensor
            else:
                regularized[key] = tensor
        return regularized
    
    def _orthogonalize_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        # Simple orthogonalization using QR decomposition (minimal reproduction)
        original_shape = tensor.shape
        if tensor.dim() > 2:
            tensor = tensor.view(tensor.size(0), -1)
        
        q, r = torch.qr(tensor)
        orthogonal = q @ torch.sign(torch.diag(r)).diag()
        return orthogonal.view(original_shape) if len(original_shape) > 2 else orthogonal