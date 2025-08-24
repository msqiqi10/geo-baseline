# Federated Learning Baselines

重构后的联邦学习框架，支持同构和异构YOLO模型的多种联邦学习算法。

## 项目结构

```
baselines/
├── core/                           # 核心框架模块
│   ├── __init__.py                # 模块导入
│   ├── federated_core.py          # 配置管理
│   ├── data_loader.py             # 数据加载
│   ├── metrics_evaluator.py       # 指标评估
│   ├── aggregators.py             # 基础聚合策略
│   ├── federated_trainer.py       # 同构训练框架
│   ├── elastic_models.py          # 弹性模型组件
│   ├── heterogeneous_aggregators.py # 异构聚合策略
│   ├── heterogeneous_trainer.py   # 异构训练框架
│   └── addon_aggregators.py       # 扩展算法聚合器
├── algorithms/                     # 算法实现
│   ├── fedavg_refactored.py       # 标准FedAvg
│   ├── fedprox_refactored.py      # 标准FedProx
│   ├── hetero_fedavg.py           # 异构FedAvg
│   ├── hierarchical3d_fedavg.py   # 分层3D联邦学习
│   ├── hyperflaw_fedavg.py        # 恶劣天气自适应FL
│   └── fedsto.py                  # 半监督目标检测FL
├── legacy/                         # 旧版本代码
├── run_fedavg_10clients.sh        # FedAvg启动脚本
├── run_fedprox_10clients.sh       # FedProx启动脚本
├── run_hetero_fedavg_10clients.sh # 异构FedAvg启动脚本
└── run_addon_algorithms.sh        # 扩展算法启动脚本
```

## 使用方式

### 同构联邦学习 (Homogeneous FL)

**标准FedAvg**
```bash
cd algorithms
python fedavg_refactored.py \
  --data /path/to/data.yaml \
  --weights /path/to/yolo11l.pt \
  --clients 10 \
  --rounds 5
```

**标准FedProx**
```bash
cd algorithms  
python fedprox_refactored.py \
  --data /path/to/data.yaml \
  --weights /path/to/yolo11l.pt \
  --clients 10 \
  --rounds 5 \
  --mu 0.01
```

### 异构联邦学习 (Heterogeneous FL)

**异构FedAvg (混合弹性和完整模型)**
```bash
cd algorithms
python hetero_fedavg.py \
  --federated-clients-dir /path/to/10clients \
  --weights /path/to/yolo11l.pt \
  --rounds 8 \
  --elastic-ratio 0.6 \
  --target-reduction 0.3
```


### 快速启动脚本

**同构FL (10个客户端)**
```bash
bash run_fedavg_10clients.sh    # 标准FedAvg
bash run_fedprox_10clients.sh   # 标准FedProx
```

**异构FL (10个客户端)**
```bash
bash run_hetero_fedavg_10clients.sh    # 异构FedAvg (混合弹性/完整模型)
```

### 扩展算法 (Addon Algorithms)

**论文复现算法 (<10行代码变更)**
```bash
cd algorithms
# Paper 1: 分层3D联邦学习 (MDP网络选择)
python hierarchical3d_fedavg.py --federated-clients-dir /path/to/clients

# Paper 2: 恶劣天气自适应FL (天气感知BN + 双曲空间)  
python hyperflaw_fedavg.py --federated-clients-dir /path/to/clients --weather-conditions clear rain fog

# Paper 3: 半监督目标检测FL (两阶段选择训练)
python fedsto.py --federated-clients-dir /path/to/clients --stage1-rounds 3
```

**一键运行所有扩展算法**
```bash
bash run_addon_algorithms.sh    # 运行所有论文复现算法
```

## 核心特性

- **模块化设计**: 清晰的职责分离
- **可插拔聚合**: 策略模式支持多种算法
- **配置统一**: 单一配置结构管理所有参数
- **代码复用**: 消除90%+重复代码
- **易扩展**: 添加新算法只需几行代码

## 添加新算法

1. 在 `core/aggregators.py` 中实现新的聚合策略:
```python
class NewAggregator(AggregatorStrategy):
    def aggregate(self, client_states, global_prev=None):
        # 实现聚合逻辑
        return aggregated_state
```

2. 在 `algorithms/` 中创建新的启动脚本:
```python
from core import NewAggregator, FederatedConfig, FederatedTrainer

config = FederatedConfig(**vars(args))
trainer = FederatedTrainer(config)
aggregator = NewAggregator()
trainer.train(aggregator)
```