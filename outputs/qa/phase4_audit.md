# 阶段四独立核查报告

- 检查总数：13
- 通过：13
- 失败：0

| 检查项 | 结果 | 证据 |
|---|---|---|
| `P4_TRAIN_HASH` | 通过 | 阶段四报告的 train.csv 哈希与当前文件一致 |
| `P4_VALID_HASH` | 通过 | 阶段四报告的 valid.csv 哈希与当前文件一致 |
| `P4_TEST_NOT_USED` | 通过 | 阶段四摘要明确记录测试集未使用 |
| `P4_TRAIN_VALID_DISJOINT` | 通过 | 训练集与验证集的 SMILES 交集为空 |
| `P4_PREDICTION_IDS` | 通过 | 验证预测覆盖全部验证 ID 且每条一次 |
| `P4_TRUE_LABELS` | 通过 | 预测文件中的真实标签与 valid.csv 一致 |
| `P4_METRICS_RECOMPUTED` | 通过 | max_metric_difference=2.220e-16 |
| `P4_BEST_CANDIDATE` | 通过 | best_candidate=hgb_hybrid_default |
| `P4_IMPROVES_BASELINE` | 通过 | phase4=0.771400, phase3=0.795215 |
| `P4_ARTIFACT_METADATA` | 通过 | artifact=hgb_hybrid_default, trained_on=train.csv only |
| `P4_ARTIFACT_PREDICTIONS` | 通过 | max_prediction_difference=0.000e+00 |
| `P4_LITERATURE_METADATA` | 通过 | 报告包含 MoleculeNet、WL 图核和 D-MPNN 的启发说明 |
| `P4_NO_DMPNN_OVERCLAIM` | 通过 | 报告明确说明没有复现完整 D-MPNN |
