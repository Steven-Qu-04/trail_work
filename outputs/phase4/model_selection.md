# 阶段四：文献启发的多视角改进模型

阶段四仍使用固定的 scaffold 训练/验证/测试划分。所有模型只在训练集拟合，只用验证集比较；测试集没有读取。

## 文献思路

- Bemis 和 Murcko 的分子骨架工作支持按核心骨架评价泛化；
- MoleculeNet 使用 scaffold split 评价新骨架泛化；
- Weisfeiler-Lehman 图核通过多轮邻域标签更新描述图结构；
- D-MPNN 使用有向键消息传递学习分子表示。

本阶段没有复现完整 GNN，而是抽取“迭代聚合邻域信息”的小思路，构造确定性的 WL 图哈希，再与 Morgan 指纹和 RDKit 描述符融合。

## 模型比较

| 模型 | 特征视角 | 验证 RMSE | 验证 MAE | 验证 R² | 训练 RMSE |
|---|---|---:|---:|---:|---:|
| hist_gradient_boosting_lr_0.05 | stage3_baseline | 0.7952 | 0.6076 | 0.5492 | 0.2612 |
| hgb_hybrid_default | morgan_wl_desc | 0.7714 | 0.5934 | 0.5758 | 0.2213 |
| hgb_hybrid_regularized | morgan_wl_desc | 0.7719 | 0.5985 | 0.5752 | 0.4318 |
| hgb_hybrid_absolute_loss | morgan_wl_desc | 0.7857 | 0.6032 | 0.5599 | 0.4180 |
| hgb_wl_desc | wl_desc | 0.7944 | 0.6104 | 0.5502 | 0.2314 |
| extra_trees_hybrid | morgan_wl_desc | 0.9211 | 0.7355 | 0.3952 | 0.0309 |

## 最终选择

- 选择模型：`hgb_hybrid_default`
- 来源：`stage4_candidate`
- 验证 RMSE：0.7714
- 相对阶段三验证 RMSE 的变化：2.99%
- 阶段四候选优于阶段三 baseline；采用新的多视角模型。

## 解释与限制

- 多视角特征不是完整图神经网络，不能声称复现 D-MPNN；
- WL 和图模型只借鉴邻域聚合思想；
- 验证集仍然可能因多候选比较而略显乐观；
- 测试集保留到模型方案冻结后的最终评估。

## 输出

- `model_comparison.csv`：所有阶段四候选和 baseline；
- `valid_predictions.csv`：最终选择模型的验证预测；
- `model_selection.json`：完整摘要；
- `models/phase4_best.joblib`：最终模型 artifact。
