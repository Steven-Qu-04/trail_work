# 阶段三：经典 baseline 模型选择报告

所有候选模型只在训练集上拟合，并使用验证集选择最终方案。
本阶段没有读取或评估测试集。

## 数据

- 训练集：2644 行
- 验证集：567 行
- 测试集：未读取
- 计算设备：CPU
- GPU 使用：False
- 深度学习框架：None

## 模型选择结果

| 模型 | 验证 RMSE | 验证 MAE | 验证 R² | Spearman | 训练 RMSE |
|---|---:|---:|---:|---:|---:|
| hist_gradient_boosting_lr_0.05 | 0.7952 | 0.6076 | 0.5492 | 0.7366 | 0.2612 |
| hist_gradient_boosting_lr_0.1 | 0.8100 | 0.6224 | 0.5323 | 0.7197 | 0.3705 |
| hist_gradient_boosting_regularized | 0.8258 | 0.6431 | 0.5138 | 0.7078 | 0.4817 |
| random_forest_combined_0.2 | 0.8295 | 0.6462 | 0.5095 | 0.7156 | 0.3149 |
| random_forest_combined_sqrt | 0.9093 | 0.7169 | 0.4106 | 0.6631 | 0.2656 |
| ridge_combined_alpha_300 | 0.9754 | 0.7546 | 0.3217 | 0.6200 | 0.7473 |
| ridge_combined_alpha_100 | 0.9788 | 0.7212 | 0.3171 | 0.6670 | 0.6259 |
| ridge_morgan_alpha_30 | 0.9825 | 0.7800 | 0.3118 | 0.5511 | 0.5960 |
| ridge_combined_alpha_1000 | 0.9956 | 0.7946 | 0.2933 | 0.5581 | 0.8798 |
| ridge_morgan_alpha_100 | 0.9978 | 0.8028 | 0.2903 | 0.5174 | 0.7396 |
| ridge_combined_alpha_30 | 1.0015 | 0.7059 | 0.2850 | 0.6939 | 0.5061 |
| ridge_morgan_alpha_10 | 1.0107 | 0.7964 | 0.2718 | 0.5516 | 0.4820 |
| ridge_morgan_alpha_300 | 1.0342 | 0.8328 | 0.2375 | 0.4718 | 0.8732 |
| ridge_combined_alpha_10 | 1.0367 | 0.7244 | 0.2338 | 0.6901 | 0.4132 |
| ridge_morgan_alpha_1000 | 1.0832 | 0.8709 | 0.1636 | 0.4206 | 1.0058 |
| mean_predictor | 1.1851 | 0.9624 | -0.0012 | nan | 1.2038 |
| ridge_combined_alpha_1 | 1.2017 | 0.8452 | -0.0295 | 0.6064 | 0.2734 |
| ridge_morgan_alpha_1 | 1.2787 | 0.9807 | -0.1657 | 0.4508 | 0.3167 |
| ridge_combined_alpha_0.1 | 1.6395 | 1.1923 | -0.9161 | 0.4513 | 0.1962 |
| ridge_morgan_alpha_0.1 | 1.9799 | 1.4587 | -1.7945 | 0.3042 | 0.2288 |

## 最终选择

- 模型：`hist_gradient_boosting_lr_0.05`
- 特征：`combined`
- 参数：`{"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 31, "min_samples_leaf": 20, "l2_regularization": 1.0, "early_stopping": false, "random_state": 42}`
- 验证 RMSE：0.7952
- 验证 MAE：0.6076
- 验证 R²：0.5492

## 解释

- 均值预测器提供最低性能下限；
- Ridge 检验 Morgan 指纹中的线性信息；
- 随机森林和梯度提升检验非线性和特征组合；
- 最终模型由验证集 RMSE 最小者决定；
- 测试集必须等到模型方案冻结后才能使用。

## 基线与泛化分析

- 均值预测器验证 RMSE：1.1851；
- 最佳模型验证 RMSE：0.7952；
- 相对均值预测器的 RMSE 降低：32.90%；
- 最佳模型训练/验证 RMSE 差距：0.5340；
- 训练误差明显低于验证误差，说明模型存在过拟合风险；
- 由于验证集来自未见骨架，该结果更适合作为后续改进的基准。

## 输出文件

- `model_comparison.csv`：所有候选模型和指标；
- `valid_predictions.csv`：最佳模型的验证集预测；
- `largest_valid_errors.csv`：验证集最大误差样本；
- `model_selection.json`：完整机器可读摘要；
- 模型文件：`models/phase3_best.joblib`。
