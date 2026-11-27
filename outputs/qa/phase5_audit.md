# 阶段五独立核查报告

- 检查总数：13
- 通过：13
- 失败：0

| 检查项 | 结果 | 证据 |
|---|---|---|
| `P5_TEST_HASH` | 通过 | 测试报告记录的 test.csv 哈希与当前文件一致 |
| `P5_MODEL_HASH` | 通过 | 测试报告记录的模型哈希与当前模型一致 |
| `P5_MODEL_METADATA` | 通过 | candidate=hgb_hybrid_default, trained_on=train.csv only |
| `P5_TEST_WAS_SEALED_IN_SELECTION` | 通过 | 阶段三和阶段四均记录测试集未使用 |
| `P5_ROW_COUNT` | 通过 | input=567, predictions=567 |
| `P5_STATUS_ALL_OK` | 通过 | status_counts={'ok': 567} |
| `P5_IDS_AND_LABELS` | 通过 | 输出 ID 覆盖完整且真实标签与测试输入一致 |
| `P5_METRICS_RECOMPUTED` | 通过 | max_metric_difference=0.000e+00 |
| `P5_RESIDUALS` | 通过 | max_residual_difference=0.000e+00 |
| `P5_VALID_SMOKE_IDS` | 通过 | 验证集 smoke 预测 ID 与阶段四验证预测一致 |
| `P5_VALID_SMOKE_REPRODUCES_PHASE4` | 通过 | max_prediction_difference=0.000e+00 |
| `P5_INFERENCE_HAS_NO_TRAINING` | 通过 | fit_calls=0 |
| `P5_FEATURES_DO_NOT_ACCEPT_TARGET` | 通过 | feature_function_arguments=['artifact', 'smiles'] |
