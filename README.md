# Lipophilicity 分子性质预测

## 1. 任务简介

本项目基于仓库提供的 `Lipophilicity.csv`，从分子的 canonical SMILES
预测 pH 7.4 条件下的亲脂性目标 `logD(exp)`。这是一个单任务回归问题。

最终采用的模型为：

```text
hgb_hybrid_default
```

模型融合 Morgan 指纹、WL 图邻域哈希和 RDKit 分子描述符，并使用
HistGradientBoosting 回归。最终结果：

| 数据集 | RMSE | MAE | R² |
|---|---:|---:|---:|
| 验证集 | 0.7714 | 0.5934 | 0.5758 |
| 测试集 | 0.7581 | 0.5625 | 0.6150 |

测试集在模型冻结后只评估一次，没有根据测试结果重新调参。

## 2. 数据集检查与预处理

原始数据共 4200 行、3 列：

- `CMPD_CHEMBLID`：化合物 ID，只用于追踪，不作为模型特征；
- `exp`：目标值；
- `smiles`：分子结构文本。

只读审计发现数据不能直接用于训练：

| 问题 | 数量 |
|---|---:|
| 完全重复行 | 410 |
| 规范化后标签冲突 | 2 组，4 行 |
| RDKit 解析失败 | 2 行 |
| 超长 SMILES | 2 行 |
| 空标签 | 1 行 |
| 非数字标签 | 1 行 |
| 极端异常标签 `999999` | 1 行 |
| 空 SMILES | 1 行 |

预处理规则：

1. 将 `exp` 显式转换为有限数值；
2. 排除明显超出化学合理范围的标签；
3. 用 RDKit 解析并生成 canonical SMILES；
4. 排除空白、非法和超长 SMILES；
5. 删除完全重复记录；
6. 同一 canonical SMILES 标签相同时合并；
7. 同一 canonical SMILES 存在不同标签时排除整组；
8. 保留逐行来源、删除原因和异常状态。

清洗后保留 3778 行，删除 422 行：

```text
4200 - 3778 = 422
```

清洗数据位于：

```text
outputs/phase1/cleaned.csv
```

详细报告见：

```text
outputs/phase1/data_audit.md
```

## 3. 分子表示与输入处理

阶段三 baseline 使用：

- 2048 位 Morgan 指纹，半径 2；
- 25 个 RDKit 分子描述符。

阶段四进一步加入：

- 2048 位、半径 3 的 WL 邻域累积哈希。

最终每个分子得到：

```text
2048 Morgan + 2048 WL + 25 descriptors = 4121 features
```

WL 特征通过多轮原子邻域标签更新并哈希到固定位置。当前实现将各轮标签
累积到同一个 2048 位向量，属于对 Weisfeiler-Lehman 图核思想的压缩
近似，不是完整的逐轮独立直方图。

SMILES 解析、指纹、描述符和图哈希均在 CPU 上完成。描述符缺失值使用
训练集的中位数填补，验证集和测试集不参与填补参数的拟合。

## 4. Baseline 模型

阶段三比较了 20 个候选，包括：

- 均值预测器；
- Morgan 指纹 + Ridge；
- Morgan 指纹和描述符 + Ridge；
- Morgan 指纹和描述符 + 随机森林；
- 多个 HistGradientBoosting 配置。

最佳 baseline 为 `hist_gradient_boosting_lr_0.05`：

| 指标 | 验证集 |
|---|---:|
| RMSE | 0.7952 |
| MAE | 0.6076 |
| R² | 0.5492 |

详细结果见：

```text
outputs/phase3/model_selection.md
```

## 5. 文献启发与模型设计

本项目的 scaffold 划分与评价借鉴 MoleculeNet：

```text
Wu et al., MoleculeNet: a benchmark for molecular machine learning,
Chemical Science, 2018, DOI: 10.1039/C7SC02664A
```

WL 图邻域更新借鉴：

```text
Shervashidze et al., Weisfeiler-Lehman Graph Kernels,
Journal of Machine Learning Research, 2011
```

有向键消息传递的图模型思想参考：

```text
Yang et al., Analyzing Learned Molecular Representations for Property
Prediction, JCIM, 2019, DOI: 10.1021/acs.jcim.9b00237
```

本项目没有复现完整 GNN 或 D-MPNN，只借鉴了“迭代聚合邻域信息”的
思路，并将其简化为确定性的 WL 图哈希特征。最终模型仍是 scikit-learn
的梯度提升模型。

## 6. AI 辅助过程

本项目使用 Codex 辅助：

- 生成和修改 Python 代码；
- 整理数据审计与实验报告；
- 设计自动测试和独立核查脚本；
- 根据实际命令和输出整理 README 技术内容。

AI 生成内容不能替代真实运行和人工责任。所有主要数字均来自实际输出
文件，代码通过单元测试、独立核查、反向测试和重复训练验证。用户仍需
亲自审阅关键代码、运行核查并完成最终的真实性声明。

提高可信度的方式包括：

1. 要求 AI 给出文件、命令和证据；
2. 使用独立脚本重新计算关键条件；
3. 构造错误输入，检查核查能否发现错误；
4. 用固定随机种子重复训练；
5. 比较输入、模型和输出的 SHA256；
6. 不让测试集参与训练或调参。

## 7. 实验设置与评价方式

数据使用 Bemis-Murcko scaffold 整组划分，随机种子为 42：

| 数据集 | 行数 | 骨架组数 |
|---|---:|---:|
| train | 2644 | 1084 |
| valid | 567 | 567 |
| test | 567 | 567 |

三个集合两两之间的 SMILES 和骨架交集均为 0。

最终模型参数：

```text
learning_rate = 0.05
max_iter = 300
max_leaf_nodes = 31
min_samples_leaf = 20
l2_regularization = 1.0
random_state = 42
```

主要指标为 RMSE，同时报告 MAE、R²、Pearson、Spearman、残差和最
大误差样本。

阶段四候选只在训练集上拟合，只在验证集上比较；测试集在模型冻结前
没有被训练脚本读取。

## 8. 实验结果与分析

阶段四候选结果：

| 模型 | 验证 RMSE | 验证 MAE | 验证 R² |
|---|---:|---:|---:|
| 阶段三 baseline | 0.7952 | 0.6076 | 0.5492 |
| `hgb_hybrid_default` | 0.7714 | 0.5934 | 0.5758 |
| `hgb_hybrid_regularized` | 0.7719 | 0.5985 | 0.5752 |
| `hgb_hybrid_absolute_loss` | 0.7857 | 0.6032 | 0.5599 |
| `hgb_wl_desc` | 0.7944 | 0.6104 | 0.5502 |
| `extra_trees_hybrid` | 0.9211 | 0.7355 | 0.3952 |

最终模型相对 baseline 的验证 RMSE 降低：

```text
(0.7952 - 0.7714) / 0.7952 ≈ 2.99%
```

负 logD 分子的平均绝对误差由 1.4086 降至 1.2716。

最终测试集指标：

| 指标 | 数值 |
|---|---:|
| RMSE | 0.7581 |
| MAE | 0.5625 |
| R² | 0.6150 |
| Pearson | 0.7855 |
| Spearman | 0.7847 |

当前模型仍有明显过拟合：训练 RMSE 为 0.2213，验证 RMSE 为 0.7714。
最大测试误差约为 3.4851。测试集只有一个固定划分，不能保证模型在所
有新数据上达到相同表现。

完整结果：

```text
outputs/phase4/model_selection.md
outputs/phase5/test_report.md
outputs/final/summary.md
```

## 9. 复现与外部 test.csv 推理

### 9.1 创建环境

```powershell
conda env create -f env.yml
conda activate trail_work
```

### 9.2 准备数据

```powershell
python src/preprocess.py --input Lipophilicity.csv --output-dir outputs/phase1
python src/split.py --input outputs/phase1/cleaned.csv --output-dir outputs/phase2 --seed 42 --train-fraction 0.70 --valid-fraction 0.15
```

### 9.3 训练 baseline 和改进模型

```powershell
python src/train.py --train outputs/phase2/train.csv --valid outputs/phase2/valid.csv --output-dir outputs/phase3 --model-output models/phase3_best.joblib
python src/train_improved.py --train outputs/phase2/train.csv --valid outputs/phase2/valid.csv --baseline-summary outputs/phase3/model_selection.json --baseline-predictions outputs/phase3/valid_predictions.csv --baseline-model models/phase3_best.joblib --output-dir outputs/phase4 --model-output models/phase4_best.joblib
```

### 9.4 运行核查

```powershell
python -m unittest discover -s tests -v
python qa/verify_phases_1_2.py
python qa/verify_phase3.py
python qa/verify_phase4.py
python qa/verify_phase5.py
python src/finalize.py
```

### 9.5 使用外部 test.csv

输入文件必须包含：

```text
CMPD_CHEMBLID,exp,smiles
```

其中 `exp` 可以留空用于无标签预测。运行：

```powershell
python src/predict.py --input path/to/test.csv --output outputs/external_predictions.csv --report outputs/external_report.json --report-md outputs/external_report.md --model models/phase4_best.joblib
```

输出包括：

- 每行真实值、预测值、残差和绝对误差；
- 非法 SMILES 或标签错误原因；
- RMSE、MAE、R²、Pearson、Spearman；
- 残差统计和最大误差样本。

推理脚本不会重新训练。真实标签只用于预测后的指标计算，不进入模型输入。

## 10. 主要文件与环境

```text
src/
├── preprocess.py          # 数据审计与清洗
├── split.py               # Murcko scaffold 划分
├── features.py            # Morgan 和 RDKit 描述符
├── graph_features.py      # WL 图邻域哈希
├── train.py               # 经典 baseline
├── train_improved.py      # 多视角改进模型
├── predict.py             # 外部 test.csv 推理接口
└── finalize.py            # 最终结果与哈希清单

qa/                        # 各阶段独立核查
tests/                     # 单元测试和接口测试
models/                    # 最终模型和模型清单
outputs/phase1-5/          # 各阶段实际结果
outputs/final/             # 最终汇总与质量报告
```

环境配置见根目录 `env.yml`。

## 11. 手写内容与真实性声明

- 本次任务中遇到的最大问题，以及你的处理过程：
本次项目中遇到的最大的问题是代码审查的问题，针对这个问题，我进行了资料的搜索，还向学长学姐请教，虽然还没有一个可复用的想法，但也算有所思考
- 你认为当前模型最薄弱的环节：
模型的过拟合问题
- 如果继续研究，你最想改进什么：
在模型方面进行改进，特征方面已经比较齐全了
- 对代码和结果真实性的承诺：
我承诺，代码和结果均存在真实性
- 对代码实际功能、实验结果和提交内容承担责任的声明：
我对代码实际功能、实验结果和提交内容承担责任
