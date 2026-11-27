# 阶段一：数据审计与预处理报告

本报告由 `src/preprocess.py` 自动生成，原始 CSV 未被覆盖。

## 总体结果

| 项目 | 数值 |
|---|---:|
| 输入行数 | 4200 |
| 保留行数 | 3778 |
| 删除行数 | 422 |
| 原始完全重复行 | 410 |
| 规范化后同标签重复并归并行 | 0 |
| 规范化后标签冲突组 | 2 |
| 因标签冲突排除的行 | 4 |
| RDKit 解析失败 | 2 |
| 超长 SMILES | 2 |

## 标签统计

| 数据 | 数量 | 均值 | 标准差 | 最小值 | 中位数 | 最大值 |
|---|---:|---:|---:|---:|---:|---:|
| 清洗前 | 4198 | 240.3955 | 15433.9610 | -1.5000 | 2.3600 | 999999.0000 |
| 清洗后 | 3778 | 2.1841 | 1.2042 | -1.5000 | 2.3600 | 4.5000 |

## 删除原因

| 原因 | 行数 |
|---|---:|
| `duplicate_exact_input` | 410 |
| `conflicting_labels_same_canonical_smiles` | 4 |
| `smiles_rdkit_parse_failed` | 2 |
| `smiles_too_long` | 2 |
| `label_blank` | 1 |
| `label_non_numeric` | 1 |
| `label_out_of_domain_range` | 1 |
| `smiles_blank` | 1 |

## 规范化后标签冲突

同一规范化 SMILES 存在不同标签时，无法判断哪个标签可靠，因此该组样本全部排除出监督训练数据。

| SMILES | ID 和标签 |
|---|---|
| `CC(C)C(NC(=O)Cn1c(-c2ccccc2)ccc(NC(=O)CN2C(=O)CCC2=O)c1=O)C(=O)C(F)(F)F` | CHEMBL325713: 0.96, CHEMBL987654321: -1.03 |
| `O=C(O)C[C@H](O)C[C@H](O)/C=C/c1c(C2CC2)nc2ccccc2c1-c1ccc(F)cc1` | CHEMBL1201753: 0.91, ljiohohoihoa: 3.44 |

## ID 检查

- 符合 `CHEMBL` 后接数字格式的 ID：4191 行；
- 不符合该格式的 ID：9 行；
- ID 仅用于追踪和审计，不作为模型特征；
- 非标准 ID 不会被当作分子真实性或标签可靠性的唯一证据。

## 输出文件

- `cleaned.csv`：清洗后的标准三列数据，`smiles` 已规范化；
- `record_audit.csv`：逐行审计结果；
- `excluded_records.csv`：被排除记录及原因；
- `conflict_groups.csv`：规范化后标签冲突明细；
- `label_distribution.csv`：清洗后标签分布；
- `data_audit.json`：完整机器可读摘要。
