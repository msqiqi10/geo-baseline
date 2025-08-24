"""
Heterogeneous Aggregation Strategy for Mixed Client Types
Supports elastic and full YOLO models with fingerprint alignment
Only HeterogeneousFedAvg is included (HeterogeneousFedProx removed)
"""
import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from collections import OrderedDict
import numpy as np

from .aggregators import AggregatorStrategy
from .elastic_models import ElasticYOLOModel, FingerprintComputer


class HeterogeneousFedAvgAggregator(AggregatorStrategy):
    """
    Heterogeneous FedAvg supporting mixed client types:
    - Elastic clients (reduced parameters)
    - Full clients (complete parameters) 
    - Rigid parameter aggregation + fingerprint alignment
    """
    
    def __init__(self, fingerprint_dim: int = 256, lambda_fp: float = 0.1):
        self.fingerprint_dim = fingerprint_dim
        self.lambda_fp = lambda_fp  # Fingerprint regularization weight
        self.global_fingerprint = torch.zeros(fingerprint_dim)
        self.fingerprint_computer = FingerprintComputer(fingerprint_dim)
    
    def aggregate(self, client_data: List[Dict], 
                  global_prev_state: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        """
        Aggregate parameters from heterogeneous clients
        
        Args:
            client_data: List of dicts containing:
                - 'rigid_params': OrderedDict of rigid parameters
                - 'fingerprint': torch.Tensor fingerprint 
                - 'weight': float client weight
                - 'client_type': str ('elastic' or 'full')
        """
        if not client_data:
            raise ValueError("No client data provided for heterogeneous aggregation.")
        
        # Separate rigid parameters and fingerprints
        rigid_params_list = [data['rigid_params'] for data in client_data]
        fingerprints = [data['fingerprint'] for data in client_data]
        weights = [data['weight'] for data in client_data]
        
        # Aggregate rigid parameters (standard FedAvg)
        aggregated_rigid = self._aggregate_rigid_params(rigid_params_list, weights)
        
        # Aggregate fingerprints (weighted average)
        aggregated_fingerprint = self._aggregate_fingerprints(fingerprints, weights)
        
        # Update global fingerprint
        self.global_fingerprint = aggregated_fingerprint.cpu()
        
        return aggregated_rigid
    
    def _aggregate_rigid_params(self, rigid_params_list: List[OrderedDict], 
                               weights: List[float]) -> OrderedDict:
        """Aggregate rigid parameters using weighted average"""
        if not rigid_params_list:
            return OrderedDict()
        
        aggregated = OrderedDict()
        total_weight = sum(weights)
        
        # Get all parameter keys
        all_keys = set()
        for params in rigid_params_list:
            all_keys.update(params.keys())
        
        for key in all_keys:
            # Collect parameters for this key
            params_for_key = []
            weights_for_key = []
            
            for i, params in enumerate(rigid_params_list):
                if key in params:
                    params_for_key.append(params[key])
                    weights_for_key.append(weights[i])
            
            if params_for_key:
                # Weighted average
                weighted_sum = torch.zeros_like(params_for_key[0])
                total_key_weight = sum(weights_for_key)
                
                for param, weight in zip(params_for_key, weights_for_key):
                    weighted_sum += param * (weight / total_key_weight)
                
                aggregated[key] = weighted_sum
        
        return aggregated
    
    def _aggregate_fingerprints(self, fingerprints: List[torch.Tensor], 
                               weights: List[float]) -> torch.Tensor:
        """Aggregate fingerprints using weighted average"""
        if not fingerprints:
            return torch.zeros(self.fingerprint_dim)
        
        # Ensure all fingerprints are on the same device
        device = fingerprints[0].device
        aggregated = torch.zeros(self.fingerprint_dim, device=device)
        total_weight = sum(weights)
        
        for fp, weight in zip(fingerprints, weights):
            aggregated += fp * (weight / total_weight)
        
        return aggregated
    
    def compute_fingerprint_loss(self, client_fingerprint: torch.Tensor) -> torch.Tensor:
        """Compute fingerprint alignment loss"""
        global_fp = self.global_fingerprint.to(client_fingerprint.device)
        return F.mse_loss(client_fingerprint, global_fp)
    
    def update_fingerprint_weight(self, round_num: int):
        """Progressively increase fingerprint regularization"""
        self.lambda_fp = min(0.5, self.lambda_fp * 1.05)



class ClientTypeManager:
    """Manages client type assignment (elastic vs full)"""
    
    def __init__(self, num_clients: int, elastic_ratio: float = 0.6):
        self.num_clients = num_clients
        self.elastic_ratio = elastic_ratio
        self.num_elastic_clients = int(num_clients * elastic_ratio)
        
        # Assign client types: True = elastic, False = full
        self.client_types = {}
        for i in range(num_clients):
            self.client_types[i] = (i < self.num_elastic_clients)
    
    def is_elastic_client(self, client_id: int) -> bool:
        """Check if client should use elastic model"""
        return self.client_types.get(client_id, False)
    
    def get_client_type_summary(self) -> Dict:
        """Get summary of client type distribution"""
        elastic_clients = [i for i, is_elastic in self.client_types.items() if is_elastic]
        full_clients = [i for i, is_elastic in self.client_types.items() if not is_elastic]
        
        return {
            'elastic_clients': elastic_clients,
            'full_clients': full_clients,
            'elastic_count': len(elastic_clients),
            'full_count': len(full_clients),
            'elastic_ratio': self.elastic_ratio
        }