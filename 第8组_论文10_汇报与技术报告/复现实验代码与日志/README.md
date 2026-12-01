# 第 8 组（论文号 10）· 本地基准复现与自主拓展实验说明

本目录存放小组针对 10 号论文《A Survey of Knowledge Graph Reasoning on Graph Types: Static, Dynamic, and Multi-Modal》（IEEE TPAMI, 2024, 46(12)）编写的本地 PyTorch GPU 复现代码与原始实验输出日志。

## 一、 实验硬件与软件环境
- **操作系统**：Linux (NixOS)
- **GPU 硬件**：NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM)
- **深度学习框架**：PyTorch 2.10.0+cu130

## 二、 包含文件
- `run_experiments.py`：完整的静态（WN18RR）与动态时序（ICEWS14）模型训练、Realistic Filtered Rank 评测及细粒度拆解实验源码。
- `reproduction_results.json`：本地实测产出的完整训练收敛曲线、整体指标、11 种关系逐类拆解指标及真实测试样本 Top-5 预测记录。

## 三、 核心实验设计概要
1. **实验一（静态基准 WN18RR 复现 + 自主设计的分关系对称性诊断实验）**：
   - 在完全相同的维度（$d=256$）、自对抗负采样与过滤排名协议下对比 `TransE`、`DistMult` 与 `RotatE`；
   - 按 11 种关系逐类拆解，证实 `TransE` 在对称关系（`_derivationally_related_form`、`_also_see` 等）上因头实体自身距离为 0 抢占首位导致 `Hits@1 = 0.00%`，而 `RotatE` 兼顾对称与非对称关系取得最优表现（`MRR = 44.26%, Hits@10 = 54.50%`）。
2. **实验二（动态基准 ICEWS14 同源数据内插 vs 外推控制变量实验）**：
   - 使用同一份 `ICEWS14` 全年 90,730 条国际政治事件四元组，分别构造“跨全年随机切分（历史内插）”与“前 262 天预测年末最后 51 天（未来外推）”控制变量对照；
   - 实测验证了跨场景排名反转：`TNTComplEx` 在内插场景高居第一（`MRR = 51.01%`），但在外推场景因未来时间戳向量未在训练中更新而骤降 `20.23%`，被融合循环状态演化的 `GRU-HistKGR`（`MRR = 33.59%`）反超。
