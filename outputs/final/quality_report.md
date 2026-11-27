# 最终质量检查报告

- 自动质量检查通过：True

## 阶段核查

| 核查 | 通过 | 总数 | 结果 |
|---|---:|---:|---|
| 阶段一、二 | 26 | 26 | 通过 |
| 阶段三 | 12 | 12 | 通过 |
| 阶段四 | 13 | 13 | 通过 |
| 阶段五 | 13 | 13 | 通过 |

## 最终文件检查

- `required_files_present`：True
- `raw_rows`：4200
- `cleaned_rows`：3778
- `split_rows_match_cleaned`：True
- `model_hash_matches_test_report`：True
- `test_hash_matches_test_report`：True
- `test_untouched_during_model_selection`：True
- `model_trained_on_train_only`：True
- `all_stage_audits_passed`：True

## 环境说明

- `env.yml` 已通过 YAML 解析；
- `env.yml` 已通过 Conda 离线依赖求解 dry-run；
- 当前模型、测试报告和预测结果均来自已激活的 `trail_work` 环境；
- 尚未执行一次全新环境下载安装后再复跑全部实验的验证。

## 尚待阶段七完成

- Final README content
- User-authored authenticity statement
- Git commit
- Full clean-environment installation and experiment rerun
