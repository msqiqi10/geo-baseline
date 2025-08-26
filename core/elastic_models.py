"""
Elastic Model Components for Heterogeneous Federated Learning
Integrated from /home/zzz0054/geo-trax/yolofl/hete_fl_yolo/
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from collections import OrderedDict
import numpy as np
import copy
from ultralytics import YOLO
from ultralytics.nn.modules import Conv, C3k2, C2PSA, SPPF, Bottleneck


class ElasticConv(nn.Module):
    """Elastic convolution with reduced internal channels while maintaining I/O compatibility"""
    
    def __init__(self, original_conv: Conv, reduction_ratio: float = 0.5):
        super().__init__()
        self.in_channels = original_conv.conv.in_channels
        self.out_channels = original_conv.conv.out_channels
        self.stride = original_conv.conv.stride
        self.padding = original_conv.conv.padding
        self.kernel_size = original_conv.conv.kernel_size
        
        # Copy YOLO specific attributes
        self.f = getattr(original_conv, 'f', -1)
        self.i = getattr(original_conv, 'i', None)
        self.type = getattr(original_conv, 'type', 'conv')
        
        self.internal_channels = max(16, int(self.out_channels * (1 - reduction_ratio)))
        
        # Bottleneck architecture: input_proj -> conv -> output_proj
        self.input_proj = nn.Conv2d(self.in_channels, self.internal_channels, kernel_size=1, bias=False)
        self.conv = nn.Conv2d(self.internal_channels, self.internal_channels, 
                             kernel_size=self.kernel_size, stride=self.stride, padding=self.padding, bias=False)
        self.output_proj = nn.Conv2d(self.internal_channels, self.out_channels, kernel_size=1, bias=False)
        
        self.bn = nn.BatchNorm2d(self.out_channels, eps=0.001, momentum=0.03)
        self.act = nn.SiLU(inplace=True)
        
        # FedNSA: Pruning masks for magnitude-based pruning (10 lines implementation)
        self.register_buffer('conv_mask', torch.ones_like(self.conv.weight))
        self.register_buffer('proj_mask', torch.ones_like(self.output_proj.weight))
        self.sparsity = 0.3  # FedNSA: 30% sparsity
        # FedNSA: NAS supernet - multiple width choices [0.5, 0.75, 1.0]
        self.width_choices = [0.5, 0.75, 1.0]
        self.active_width = 1.0  # Start with full width
        self.max_width = self.internal_channels
        
        self._initialize_from_original(original_conv)
    
    def _initialize_from_original(self, original_conv: Conv):
        """Initialize using magnitude-based pruning"""
        with torch.no_grad():
            orig_weight = original_conv.conv.weight.data
            
            # Input projection: extract 1x1 projection from original 3x3/5x5 conv
            # Use global average pooling of original weights to create 1x1 projection
            if orig_weight.size(2) > 1 or orig_weight.size(3) > 1:
                # Average pool the spatial dimensions to create 1x1 kernel
                pooled_weight = orig_weight.mean(dim=(2, 3), keepdim=False)  # [out_channels, in_channels]
                
                # Select most important channels
                if self.in_channels > self.internal_channels:
                    channel_importance = pooled_weight.abs().sum(dim=0)
                    k = min(self.internal_channels, channel_importance.size(0))
                    _, important_indices = torch.topk(channel_importance, k)
                    selected_weight = pooled_weight[:self.internal_channels, important_indices[:k]]
                    self.input_proj.weight.data[:self.internal_channels, :k, 0, 0] = selected_weight
                else:
                    # Direct copy if dimensions match
                    out_size = min(orig_weight.size(0), self.internal_channels)
                    in_size = min(orig_weight.size(1), self.in_channels)
                    self.input_proj.weight.data[:out_size, :in_size, 0, 0] = pooled_weight[:out_size, :in_size]
            else:
                # Original is already 1x1, direct copy
                out_size = min(orig_weight.size(0), self.internal_channels)
                in_size = min(orig_weight.size(1), self.in_channels)
                self.input_proj.weight.data[:out_size, :in_size] = orig_weight[:out_size, :in_size]
            
            # Main conv: use most important filters
            if orig_weight.size(0) >= self.internal_channels:
                filter_importance = orig_weight.abs().sum(dim=(1, 2, 3))
                k_filters = min(self.internal_channels, filter_importance.size(0))
                _, important_filters = torch.topk(filter_importance, k_filters)
                selected_weight = orig_weight[important_filters[:k_filters]]
                
                # Safe tensor copying with bounds checking
                out_size = min(k_filters, self.conv.weight.size(0), selected_weight.size(0))
                in_size = min(selected_weight.size(1), self.conv.weight.size(1))
                self.conv.weight.data[:out_size, :in_size] = selected_weight[:out_size, :in_size]
            else:
                # Initialize with random weights if not enough filters
                self.conv.weight.data = torch.randn_like(self.conv.weight) * 0.1
            
            # Output projection: restore dimensions
            self.output_proj.weight.data = torch.randn_like(self.output_proj.weight) * 0.1
            
            # Copy batch norm parameters
            if hasattr(original_conv, 'bn'):
                self.bn.weight.data = original_conv.bn.weight.data.clone()
                self.bn.bias.data = original_conv.bn.bias.data.clone()
    
    def forward(self, x):
        out = self.input_proj(x)
        # FedNSA: Apply pruning mask during forward pass
        masked_weight = self.conv.weight * self.conv_mask
        out = F.conv2d(out, masked_weight, None, self.conv.stride, self.conv.padding)
        # FedNSA: NAS width selection - use only active channels
        active_channels = int(self.max_width * self.active_width)
        out = out[:, :active_channels]  # Select subset of channels
        # Restore full width with zero padding for compatibility
        if active_channels < self.internal_channels:
            pad_size = self.internal_channels - active_channels
            out = F.pad(out, (0, 0, 0, 0, 0, pad_size))
        out = self.output_proj(out)
        out = self.bn(out)
        return self.act(out)
    
    def update_pruning_mask(self):
        """FedNSA: Update pruning masks based on magnitude"""
        with torch.no_grad():
            # Magnitude-based pruning for conv layer
            weight_magnitude = self.conv.weight.abs().view(-1)
            k = int((1 - self.sparsity) * weight_magnitude.numel())
            threshold, _ = torch.kthvalue(weight_magnitude, weight_magnitude.numel() - k)
            self.conv_mask = (self.conv.weight.abs() >= threshold).float()
    
    def sample_width(self):
        """FedNSA: Sample random width for NAS"""
        self.active_width = np.random.choice(self.width_choices)
    
    def get_rigid_params(self) -> Dict[str, torch.Tensor]:
        """Get rigid parameters that participate in FedAvg"""
        return {
            'output_proj.weight': self.output_proj.weight,
            'bn.weight': self.bn.weight,
            'bn.bias': self.bn.bias
        }


class ElasticYOLOModel:
    """Factory for creating elastic YOLO models"""
    
    @staticmethod
    def create_elastic_model(base_model: YOLO, target_reduction: float = 0.3) -> YOLO:
        """Create elastic version of YOLO model"""
        elastic_model = copy.deepcopy(base_model)
        
        # Replace Conv layers with ElasticConv
        ElasticYOLOModel._replace_conv_layers(elastic_model.model, target_reduction)
        
        return elastic_model
    
    @staticmethod
    def _replace_conv_layers(model, reduction_ratio: float):
        """Recursively replace Conv layers with ElasticConv"""
        for name, module in model.named_children():
            if isinstance(module, Conv):
                # Replace with ElasticConv
                elastic_conv = ElasticConv(module, reduction_ratio)
                setattr(model, name, elastic_conv)
            else:
                # Recurse into submodules
                ElasticYOLOModel._replace_conv_layers(module, reduction_ratio)
    
    @staticmethod
    def extract_rigid_params(model: YOLO) -> OrderedDict:
        """Extract rigid parameters from elastic model"""
        rigid_params = OrderedDict()
        
        def extract_from_module(module, prefix=""):
            for name, child in module.named_children():
                child_prefix = f"{prefix}.{name}" if prefix else name
                
                if isinstance(child, ElasticConv):
                    # Get rigid parameters from elastic conv
                    for param_name, param in child.get_rigid_params().items():
                        rigid_params[f"{child_prefix}.{param_name}"] = param.clone()
                elif hasattr(child, 'weight'):
                    # Regular parameters
                    rigid_params[f"{child_prefix}.weight"] = child.weight.clone()
                    if hasattr(child, 'bias') and child.bias is not None:
                        rigid_params[f"{child_prefix}.bias"] = child.bias.clone()
                else:
                    # Recurse
                    extract_from_module(child, child_prefix)
        
        extract_from_module(model.model)
        return rigid_params


class FingerprintComputer:
    """Computes fingerprints for elastic model alignment"""
    
    def __init__(self, fingerprint_dim: int = 256, device: str = "cuda"):
        self.fingerprint_dim = fingerprint_dim
        # Handle device string properly
        if device.isdigit():
            self.device = f"cuda:{device}"
        elif device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
    
    def compute_fingerprint(self, model: YOLO, client_id: int = 0) -> torch.Tensor:
        """Compute fingerprint for elastic model using Gaussian noise"""
        model.model.eval()
        with torch.no_grad():
            # Generate consistent noise for fingerprint
            torch.manual_seed(42 + client_id)  # Consistent seed
            noise = torch.randn(1, 3, 640, 640).to(self.device)
            
            try:
                # Forward pass to get features
                features = model.model(noise)
                
                # Handle different output formats
                if isinstance(features, (list, tuple)):
                    features = features[0] if len(features) > 0 else features
                
                # Flatten and project to fingerprint dimension
                flat_features = features.view(features.size(0), -1)
                
                if flat_features.size(1) != self.fingerprint_dim:
                    if flat_features.size(1) > self.fingerprint_dim:
                        fingerprint = flat_features[:, :self.fingerprint_dim]
                    else:
                        fingerprint = F.pad(flat_features, (0, self.fingerprint_dim - flat_features.size(1)))
                else:
                    fingerprint = flat_features
                
                return fingerprint.squeeze(0)
                
            except Exception as e:
                print(f"Warning: Fingerprint computation failed: {e}")
                return torch.zeros(self.fingerprint_dim).to(self.device)