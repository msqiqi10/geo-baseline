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
    - Optional server-side optimizer (FedAdam/FedYogi)
    """
    
    def __init__(self, fingerprint_dim: int = 256, lambda_fp: float = 0.1, 
                 server_optimizer: str = 'fedadam', server_lr: float = 0.01):
        self.fingerprint_dim = fingerprint_dim
        self.lambda_fp = lambda_fp  # Fingerprint regularization weight
        self.global_fingerprint = torch.zeros(fingerprint_dim)
        self.fingerprint_computer = FingerprintComputer(fingerprint_dim)
        
        # Server-side optimizer configuration
        self.server_optimizer = server_optimizer.lower()
        self.server_lr = server_lr
        
        # Initialize optimizer state
        self.momentum = {}  # First moment (for FedAdam)
        self.variance = {}  # Second moment (for FedAdam/FedYogi)
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
        self.t = 0  # Time step
    
    def aggregate(self, client_data: List[Dict], 
                  global_prev_state: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        """
        Aggregate parameters from heterogeneous clients with server optimizer
        
        Args:
            client_data: List of dicts containing:
                - 'rigid_params': OrderedDict of rigid parameters
                - 'fingerprint': torch.Tensor fingerprint 
                - 'weight': float client weight
                - 'client_type': str ('elastic' or 'full')
            global_prev_state: Previous global state for computing pseudo-gradients
        """
        if not client_data:
            raise ValueError("No client data provided for heterogeneous aggregation.")
        
        # Separate rigid parameters and fingerprints
        rigid_params_list = [data['rigid_params'] for data in client_data]
        fingerprints = [data['fingerprint'] for data in client_data]
        weights = [data['weight'] for data in client_data]
        
        # Aggregate rigid parameters
        aggregated_rigid = self._aggregate_rigid_params(rigid_params_list, weights)
        
        # Apply server-side optimizer if enabled and we have previous state
        if self.server_optimizer != 'none' and global_prev_state is not None:
            aggregated_rigid = self._apply_server_optimizer(aggregated_rigid, global_prev_state)
        
        # Aggregate fingerprints (weighted average)
        aggregated_fingerprint = self._aggregate_fingerprints(fingerprints, weights)
        
        # Update global fingerprint
        self.global_fingerprint = aggregated_fingerprint.cpu()
        
        return aggregated_rigid
    
    def _aggregate_rigid_params(self, rigid_params_list: List[OrderedDict], 
                               weights: List[float]) -> OrderedDict:
        """Aggregate rigid parameters with selective layer handling"""
        if not rigid_params_list:
            return OrderedDict()
        
        aggregated = OrderedDict()
        total_weight = sum(weights)
        
        # Get all parameter keys and analyze contribution patterns
        all_keys = set()
        key_contribution_count = {}
        
        for params in rigid_params_list:
            all_keys.update(params.keys())
            for key in params.keys():
                key_contribution_count[key] = key_contribution_count.get(key, 0) + 1
        
        total_clients = len(rigid_params_list)
        
        for key in all_keys:
            # Collect parameters for this key
            params_for_key = []
            weights_for_key = []
            
            for i, params in enumerate(rigid_params_list):
                if key in params:
                    params_for_key.append(params[key])
                    weights_for_key.append(weights[i])
            
            if params_for_key:
                # Check if this is a shared layer (contributed by most clients)
                contribution_ratio = key_contribution_count[key] / total_clients
                is_shared_layer = contribution_ratio > 0.5
                
                # Weighted average with optional scaling for unique layers
                weighted_sum = torch.zeros_like(params_for_key[0])
                total_key_weight = sum(weights_for_key)
                
                for param, weight in zip(params_for_key, weights_for_key):
                    weighted_sum += param * (weight / total_key_weight)
                
                # Apply selective learning rate for unique layers (slower updates)
                if not is_shared_layer and 'bn' not in key and 'bias' not in key:
                    # Unique layers get slower updates (momentum-like effect)
                    weighted_sum = weighted_sum * 0.7  # Reduce update magnitude
                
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
    
    def _apply_server_optimizer(self, aggregated: OrderedDict, 
                                prev_state: Dict[str, torch.Tensor]) -> OrderedDict:
        """Apply server-side optimizer (FedAdam or FedYogi)"""
        self.t += 1
        optimized = OrderedDict()
        
        for key in aggregated.keys():
            if key not in prev_state:
                # No previous state, use aggregated value directly
                optimized[key] = aggregated[key]
                continue
            
            # Compute pseudo-gradient (difference from previous state)
            pseudo_grad = prev_state[key].cpu() - aggregated[key]
            
            if self.server_optimizer == 'fedadam':
                # FedAdam optimizer
                if key not in self.momentum:
                    self.momentum[key] = torch.zeros_like(pseudo_grad)
                    self.variance[key] = torch.zeros_like(pseudo_grad)
                
                # Update biased moments
                self.momentum[key] = self.beta1 * self.momentum[key] + (1 - self.beta1) * pseudo_grad
                self.variance[key] = self.beta2 * self.variance[key] + (1 - self.beta2) * (pseudo_grad ** 2)
                
                # Bias correction
                m_hat = self.momentum[key] / (1 - self.beta1 ** self.t)
                v_hat = self.variance[key] / (1 - self.beta2 ** self.t)
                
                # Apply update
                optimized[key] = aggregated[key] + self.server_lr * m_hat / (torch.sqrt(v_hat) + self.epsilon)
            
            elif self.server_optimizer == 'fedyogi':
                # FedYogi optimizer (adaptive learning rate)
                if key not in self.momentum:
                    self.momentum[key] = torch.zeros_like(pseudo_grad)
                    self.variance[key] = torch.zeros_like(pseudo_grad)
                
                # Update first moment
                self.momentum[key] = self.beta1 * self.momentum[key] + (1 - self.beta1) * pseudo_grad
                
                # FedYogi: adaptive second moment with sign-based update
                variance_update = (1 - self.beta2) * (pseudo_grad ** 2)
                sign = torch.sign(self.variance[key] - variance_update)
                self.variance[key] = self.variance[key] + sign * variance_update
                
                # Bias correction
                m_hat = self.momentum[key] / (1 - self.beta1 ** self.t)
                v_hat = self.variance[key] / (1 - self.beta2 ** self.t)
                
                # Apply update
                optimized[key] = aggregated[key] + self.server_lr * m_hat / (torch.sqrt(torch.abs(v_hat)) + self.epsilon)
            
            else:
                # No server optimizer, use aggregated value
                optimized[key] = aggregated[key]
        
        return optimized



class ClientTypeManager:
    """Manages client type assignment (elastic vs full) with dynamic scheduling"""
    
    def __init__(self, num_clients: int, elastic_ratio: float = 0.6, 
                 elastic_schedule: str = 'gradual', warmup_rounds: int = 5):
        self.num_clients = num_clients
        self.initial_elastic_ratio = elastic_ratio
        self.current_elastic_ratio = elastic_ratio
        self.elastic_schedule = elastic_schedule  # 'fixed', 'gradual', 'adaptive'
        self.warmup_rounds = warmup_rounds
        self.current_round = 0
        
        # Start with fewer elastic clients if using gradual schedule
        if elastic_schedule == 'gradual':
            self.current_elastic_ratio = min(0.2, elastic_ratio)  # Start with 20% elastic
        
        self.num_elastic_clients = int(num_clients * self.current_elastic_ratio)
        
        # Assign client types: True = elastic, False = full
        self.client_types = {}
        self._update_client_types()
    
    def is_elastic_client(self, client_id: int) -> bool:
        """Check if client should use elastic model"""
        return self.client_types.get(client_id, False)
    
    def update_round(self, round_num: int):
        """Update client types based on round number and schedule"""
        self.current_round = round_num
        
        if self.elastic_schedule == 'gradual':
            # Gradually increase elastic ratio over warmup period
            if round_num <= self.warmup_rounds:
                progress = round_num / self.warmup_rounds
                self.current_elastic_ratio = min(
                    self.initial_elastic_ratio,
                    0.2 + (self.initial_elastic_ratio - 0.2) * progress
                )
                self._update_client_types()
                print(f"  Elastic ratio updated to {self.current_elastic_ratio:.2f} (round {round_num})")
        
        elif self.elastic_schedule == 'adaptive':
            # Could implement adaptive scheduling based on performance metrics
            pass
    
    def _update_client_types(self):
        """Update client type assignments based on current ratio"""
        self.num_elastic_clients = int(self.num_clients * self.current_elastic_ratio)
        
        # Reassign client types
        for i in range(self.num_clients):
            self.client_types[i] = (i < self.num_elastic_clients)
    
    def get_client_type_summary(self) -> Dict:
        """Get summary of client type distribution"""
        elastic_clients = [i for i, is_elastic in self.client_types.items() if is_elastic]
        full_clients = [i for i, is_elastic in self.client_types.items() if not is_elastic]
        
        return {
            'elastic_clients': elastic_clients,
            'full_clients': full_clients,
            'elastic_count': len(elastic_clients),
            'full_count': len(full_clients),
            'elastic_ratio': self.current_elastic_ratio,
            'target_ratio': self.initial_elastic_ratio
        }