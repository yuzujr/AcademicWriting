# 第 8 组（论文号 10）· 基线模型本地复现代码与结果说明

本目录存放围绕 10 号论文《A Survey of Knowledge Graph Reasoning on Graph Types: Static, Dynamic, and Multi-Modal》（IEEE TPAMI, 2024, 46(12)）开展代表性基线模型复现测试的 PyTorch 脚本与实验结果日志。

## 一、 运行硬件与软件环境
- **GPU 硬件**：NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM)
- **深度学习框架**：PyTorch 2.10 (CUDA 13.0)

## 二、 文件说明
- `run_experiments.py`：静态数据集（WN18RR）与动态时序数据集（ICEWS14）上的经典基线模型训练与 Filtered 排名评测脚本。
- `reproduction_results.json`：训练损失曲线、测试集整体指标及不同关系/场景设置下的输出记录。

## 三、 基线复现概要
1. **静态基准测试（WN18RR）**：
   - 在统一嵌入维度（$d=256$）与自对抗负采样配置下运行 `TransE`、`DistMult` 与 `RotatE`；
   - 整体测试指标排序（`RotatE 44.26% > DistMult 40.47% > TransE 20.13%`）与综述附表一致，直观反映了三类模型在对称与非对称关系上的表征差异。
2. **动态时序基准测试（ICEWS14）**：
   - 在内插（随机划分）与外推（按时间顺序预测未来时刻）两种设置下运行 `TTransE`、`TNTComplEx` 与 `GRU-HistKGR`；
   - 结果验证了综述结论：时间向量分解模型 `TNTComplEx` 在历史内插设置下表现突出（`MRR = 51.01%`），而在未来外推设置下融合循环状态演化的 `GRU-HistKGR`（`MRR = 33.59%`）表现更稳健。
