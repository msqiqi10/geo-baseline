#!/bin/bash

# Example: How to use --save-models flag with federated learning algorithms

echo "=============================================="
echo "Federated Learning --save-models Flag Examples"
echo "=============================================="

# Example 1: FedAvg WITHOUT saving models (default - saves disk space)
echo "1. FedAvg without saving models (space-efficient):"
echo "python fedavg_refactored.py --rounds 3 --local-epochs 2 --federated-clients-dir /path/to/clients"
echo ""

# Example 2: FedAvg WITH saving models (for analysis/debugging)
echo "2. FedAvg with saving models (for debugging):"
echo "python fedavg_refactored.py --rounds 3 --local-epochs 2 --federated-clients-dir /path/to/clients --save-models"
echo ""

# Example 3: Hetero-FedAvg without saving models
echo "3. Hetero-FedAvg without saving models:"
echo "python hetero_fedavg.py --rounds 5 --elastic-ratio 0.5 --federated-clients-dir /path/to/clients"
echo ""

# Example 4: Addon algorithms without saving models
echo "4. Hierarchical 3D FedAvg without saving models:"
echo "python hierarchical3d_fedavg.py --rounds 3 --hierarchy-levels 2 --federated-clients-dir /path/to/clients"
echo ""

echo "=============================================="
echo "Key Benefits:"
echo "- Default (no --save-models): Saves significant disk space"
echo "- With --save-models: Keeps all model checkpoints for analysis"
echo "- All algorithms support this flag consistently"
echo "=============================================="