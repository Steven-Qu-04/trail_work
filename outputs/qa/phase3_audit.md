# 阶段三独立核查报告

- 检查总数：12
- 通过：12
- 失败：0

| 检查项 | 结果 | 证据 |
|---|---|---|
| `P3_TRAIN_HASH` | 通过 | 模型选择摘要记录的 train.csv 哈希与当前文件一致 |
| `P3_VALID_HASH` | 通过 | 模型选择摘要记录的 valid.csv 哈希与当前文件一致 |
| `P3_TEST_NOT_USED` | 通过 | 阶段三摘要明确记录测试集未使用 |
| `P3_TRAIN_VALID_DISJOINT` | 通过 | 训练集和验证集的 SMILES 交集为空 |
| `P3_PREDICTION_IDS` | 通过 | 验证预测覆盖全部验证 ID 且每条仅一次 |
| `P3_TRUE_LABELS` | 通过 | 预测文件中的真实标签与 valid.csv 完全一致 |
| `P3_METRICS_RECOMPUTED` | 通过 | max_metric_difference=1.110e-16 |
| `P3_BEST_CANDIDATE` | 通过 | best=hist_gradient_boosting_lr_0.05 |
| `P3_MODEL_ARTIFACT_METADATA` | 通过 | artifact=hist_gradient_boosting_lr_0.05, trained_on=train.csv only |
| `P3_ARTIFACT_PREDICTIONS` | 通过 | max_prediction_difference=0.000e+00 |
| `P3_BEATS_MEAN_BASELINE` | 通过 | best_rmse=0.7952, mean_rmse=1.1851 |
| `P3_VALIDATION_ONLY_SELECTION` | 通过 | 阶段三输入摘要中没有测试集路径 |
