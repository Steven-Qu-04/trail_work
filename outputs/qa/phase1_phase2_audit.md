# 阶段一、二独立核查报告

该报告由 `qa/verify_phases_1_2.py` 生成。脚本不导入阶段一、阶段二的主程序，独立读取原始数据、中间结果和最终输出。

- 检查总数：26
- 通过：26
- 失败：0

| 检查项 | 结果 | 证据 |
|---|---|---|
| `P1_RAW_SHA256` | 通过 | 阶段一报告记录的原始数据哈希与当前文件一致 |
| `P1_AUDIT_ROW_COUNT` | 通过 | raw=4200, record_audit=4200 |
| `P1_AUDIT_SOURCE_ROWS` | 通过 | 逐行审计覆盖 CSV 的每一个数据行且没有重复来源行 |
| `P1_KEPT_COUNT_MATCHES_CLEAN` | 通过 | kept audit=3778, cleaned=3778 |
| `P1_REMOVED_COUNT_MATCHES_AUDIT` | 通过 | excluded audit=422, excluded file=422 |
| `P1_KEPT_AND_EXCLUDED_DISJOINT` | 通过 | kept 与 excluded 的来源行互不重叠 |
| `P1_CLEAN_SCHEMA` | 通过 | columns=['CMPD_CHEMBLID', 'exp', 'smiles'] |
| `P1_CLEAN_NO_MISSING` | 通过 | missing={'CMPD_CHEMBLID': 0, 'exp': 0, 'smiles': 0} |
| `P1_CLEAN_UNIQUE_IDS_AND_SMILES` | 通过 | duplicate_ids=0, duplicate_smiles=0 |
| `P1_CLEAN_LABELS_NUMERIC` | 通过 | dtype=float64 |
| `P1_CLEAN_LABEL_RANGE` | 通过 | range=[-1.5, 4.5] |
| `P1_CLEAN_CANONICAL_SMILES` | 通过 | 全部清洗后 SMILES 重新解析并规范化后与原值一致 |
| `P1_CLEAN_TRACES_TO_RAW` | 通过 | trace_failures=[], total=0 |
| `P1_EXACT_DUPLICATE_COUNT` | 通过 | recomputed=410 |
| `P1_CONFLICT_REPORT` | 通过 | 阶段一报告记录 2 组、4 行标签冲突 |
| `P2_CLEAN_SHA256` | 通过 | 阶段二报告记录的输入哈希与当前 cleaned.csv 一致 |
| `P2_ASSIGNMENT_ROW_COUNT` | 通过 | assignments=3778, cleaned=3778 |
| `P2_ASSIGNMENT_UNIQUE_IDS_AND_SMILES` | 通过 | split_assignments 中 ID 和 SMILES 均唯一 |
| `P2_PARTITION_EXACT` | 通过 | 三个子集的 ID 并集严格等于清洗数据 ID 集合 |
| `P2_NO_ID_OVERLAP` | 通过 | pairwise_id_overlap={'train-valid': 0, 'train-test': 0, 'valid-test': 0} |
| `P2_SPLIT_COUNTS` | 通过 | counts={'train': 2644, 'valid': 567, 'test': 567} |
| `P2_SUBSET_FILES_MATCH_ASSIGNMENTS` | 通过 | mismatched_split_files=0 |
| `P2_SCAFFOLDS_RECOMPUTED` | 通过 | 独立重算的 Murcko 骨架和分组键与阶段二输出完全一致 |
| `P2_NO_SCAFFOLD_OVERLAP` | 通过 | pairwise_scaffold_overlap={'train-valid': 0, 'train-test': 0, 'valid-test': 0} |
| `P2_GROUPS_NOT_SPLIT` | 通过 | groups_crossing_splits=0 |
| `P2_LABELS_MATCH_CLEAN` | 通过 | label_mismatches=0 |
