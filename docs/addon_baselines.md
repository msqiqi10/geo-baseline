# Federated Learning Methods: Implementation Abstractions

## 1. Joint Air-Ground Distributed Federated Learning (Paper 1)

**Method:** Hierarchical 3D Federated Learning with MDP-based Network Selection

**To adapt FedAvg to this method:**
Introduce a hierarchical 3D architecture where VTs select between RSUs, UAVs, or HAP nodes based on network selection decisions (using MDP with time-dependent state transition probabilities), perform distributed FedAvg at intermediate layers (RSUs/UAVs), and optimize the joint FL process cost including latency, energy, and FL penalty through proper network selection strategies.

**Key Components:**
- Hierarchical 3D network architecture (RSUs, UAVs, HAP)
- MDP-based network selection with time-dependent state transitions
- Distributed FedAvg at intermediate layers
- Joint optimization of latency, energy, and FL penalty
- Selective training of backbone components

---

## 2. HyperFLAW: Hyperbolic Federated Learning for Source-Free Domain Adaptation in Adverse Weather (Paper 2)

**Method:** Weather-Aware Batch Normalization with Hyperbolic Space Prototypes

**To adapt FedAvg to HyperFLAW:**
Replace standard FedAvg aggregation with weather-aware batch normalization layers (separate BN parameters for each weather condition), implement hyperbolic space prototypes for feature alignment across heterogeneous clients (cars/drones), and add a self-training loss combined with prototypical clustering loss in hyperbolic space to handle multi-viewpoint and adverse weather conditions in a source-free federated setting.

**Key Components:**
- Weather-aware batch normalization (separate BN for each weather)
- Hyperbolic space prototypes for feature alignment
- Self-training with prototypical clustering loss
- Multi-viewpoint support (cars and drones)
- Source-free domain adaptation
- Local EMA-driven pseudo labeling

---

## 3. FedSTO: Semi-Supervised Federated Object Detection (Paper 3)

**Method:** Two-Stage Training with Selective Training and Orthogonal Enhancement

**To adapt FedAvg to FedSTO:**
Implement a two-stage training strategy where Stage 1 performs Selective Training (updating only the backbone while freezing neck and head components), followed by Stage 2 with Full Parameter Training enhanced by orthogonal regularization on non-backbone parts (neck and head), and use a local EMA-driven pseudo label assigner at each client for handling unlabeled non-IID data in object detection tasks.

**Key Components:**
- **Stage 1 - Selective Training:**
  - Update only backbone parameters
  - Freeze neck and head components
  - Reduce communication costs
  - Build robust feature representations
  
- **Stage 2 - Full Parameter Training with Orthogonal Enhancement:**
  - Train all parameters
  - Apply orthogonal regularization to neck and head
  - Promote representation divergence
  - Enhance robustness to data heterogeneity
  
- **Local EMA-driven Pseudo Label Assignment:**
  - Maintain local EMA model at each client
  - Generate high-quality pseudo labels
  - Handle non-IID unlabeled data

---

## Summary Comparison

| Method | Key Innovation | Data Handling | Architecture Focus |
|--------|---------------|---------------|-------------------|
| **Hierarchical 3D FL** | MDP-based network selection in 3D architecture | Heterogeneous vehicular data | Multi-layer network (RSU/UAV/HAP) |
| **HyperFLAW** | Hyperbolic space + weather-aware BN | Adverse weather, multi-viewpoint | Cars and drones collaboration |
| **FedSTO** | Two-stage selective training + orthogonal enhancement | Unlabeled non-IID object detection | Backbone/neck/head separation |

## Common Themes Across Methods

1. **Handling Non-IID Data:** All methods address non-IID data challenges through different approaches (network selection, weather-aware BN, selective training)

2. **Communication Efficiency:** Each method considers communication costs (selective backbone updates, hierarchical aggregation, weather-specific BNs)

3. **Domain Adaptation:** All papers tackle domain shift problems (weather conditions, viewpoints, labeled vs unlabeled)

4. **Semi-Supervised/Unsupervised Learning:** Methods work with limited or no labels at clients (pseudo labeling, self-training)

5. **Specialized Architectures:** Each proposes architectural modifications beyond vanilla FedAvg (3D hierarchy, hyperbolic space, selective freezing)s