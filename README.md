# BlossomRec 论文复现

**论文**：BlossomRec: Block-level Fused Sparse Attention Mechanism for Sequential Recommendations (WWW 2026)

**复现框架**：[ReChorus](https://github.com/THUwangcy/ReChorus)（原版代码一行未改）

---

## 项目简介

本项目复现了 BlossomRec 序列推荐模型，核心是**块级融合稀疏注意力**机制：

- **LTIS（长期兴趣选择）**：把历史序列切块，选 Top-K 重要块做注意力
- **STIS（短期兴趣选择）**：短期窗口必看 + 远处幂律衰减
- **Gate（门控融合）**：sigmoid 自适应融合长期和短期两路输出

对比基线：SASRec（标准自注意力）、GRU4Rec（循环神经网络）。

---

## 项目结构

```
BlossomRec/
├── ReChorus/src/                  # 原版 ReChorus 框架（未改）
├── mycode/
│   ├── BlossomRec.py              # 复现模型核心代码
│   ├── run.py                     # 入口脚本
│   ├── BlossomRec_ml1m.ipynb     # ml-1m 完整运行 Notebook（已跑完）
│   ├── BlossomRec_grocery.ipynb  # Grocery 完整运行 Notebook（已跑完）
│   └── code_walkthrough.md        # 逐行代码解释
├── data/                          # 数据集
│   ├── ml-1m/                     # MovieLens-1M 原始数据
│   ├── ml1m/                      # 预处理后的 ReChorus 格式
│   ├── Grocery/                   # Amazon Grocery 预处理后格式
│   ├── prepare_ml1m.py             # ml-1m 预处理脚本
│   └── prepare_grocery.py         # Grocery 预处理脚本
├── report.md                      # 复现报告（中文）
└── README.md                      # 本文件
```

---

## 环境依赖

- Python 3.15
- PyTorch 2.16.0+cpu
- numpy, pandas
- Jupyter（运行 Notebook 用）

安装：

```bash
pip install torch numpy pandas jupyter nbconvert
```

---

## 快速开始

### 方式一：用 Notebook 运行（推荐）

```bash
cd mycode
jupyter notebook BlossomRec_ml1m.ipynb
# 或
jupyter notebook BlossomRec_grocery.ipynb
```

Cell → Run All 即可跑完整流程（数据加载 → 模型训练 → 评估 → 结果汇总）。

### 方式二：用命令行运行

```bash
cd mycode
python run.py BlossomRec   # 复现目标模型
python run.py SASRec        # 对比基线一
python run.py GRU4Rec       # 对比基线二
```

---

## 数据集

| 数据集 | 用户数 | 物品数 | 训练记录数 |
|--------|--------|--------|-----------|
| MovieLens-1M | 6,040 | 3,953 | 988,129 |
| Amazon Grocery | 127,496 | 41,321 | 888,868 |

切分方式：留一法（最后 1 条做测试集，倒数第 2 条做验证集，其余做训练集）。

---

## 实验结果（10 epoch 全量训练）

### MovieLens-1M

| 模型 | HR@10 | NDCG@10 |
|------|-------|---------|
| **BlossomRec** | **0.6757** | **0.4151** |
| SASRec | 0.6578 | 0.3975 |
| GRU4Rec | 0.7543 | 0.4901 |

### Amazon Grocery

| 模型 | HR@10 | NDCG@10 |
|------|-------|---------|
| BlossomRec | 0.5192 | 0.3391 |
| **SASRec** | **0.5228** | **0.3424** |
| GRU4Rec | 0.5174 | 0.3332 |

**关键发现**：
- BlossomRec 在 ml-1m 上反超 SASRec（+1.8%），验证三路结构有效
- GRU4Rec 在小数据上表现最好（简单模型泛化强）
- Grocery 上三个模型打平（10 epoch 未充分收敛）

---

## 复现的简化处理

| 论文原文 | 本复现 | 原因 |
|---------|--------|------|
| 旋转位置编码（RoPE） | 普通可学习位置嵌入 | 简化 |
| 分组查询注意力（GQA） | 标准多头注意力 | 简化 |
| Triton/FlashAttention | 标准 PyTorch 注意力 | CPU 环境 |
| LTIS / STIS / Gate 三路 | **完整保留** | 复现重点 |

---

## 引用

```
@inproceedings{blossomrec2026,
  title={BlossomRec: Block-level Fused Sparse Attention Mechanism for Sequential Recommendations},
  booktitle={WWW},
  year={2026}
}
```

基于 [ReChorus](https://github.com/THUwangcy/ReChorus) 框架开发。
