#创建数据检查脚本


from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

from data_utils import (
    MAX_SMILES_LENGTH,
    REPORT_DIR,
    load_raw_data,
)


# 关闭 RDKit 针对非法 SMILES 的大量重复警告
RDLogger.DisableLog("rdApp.*")


def main() -> None:
    # 读取原始数据
    raw = load_raw_data()

    total_rows = len(raw)

    # 标签转数字，无法转换的会变成 NaN
    exp_values = pd.to_numeric(raw["exp"], errors="coerce")

    empty_exp = raw["exp"].eq("")
    non_numeric_exp = exp_values.isna() & ~empty_exp

    smiles = raw["smiles"]
    empty_smiles = smiles.eq("")
    #检查超长SMILES
    too_long_smiles = smiles.str.len() > MAX_SMILES_LENGTH

    # 只有非空且长度正常的 SMILES 才交给 RDKit
    can_parse = ~empty_smiles & ~too_long_smiles
    canonical_smiles = [""] * total_rows

    for row_index in raw.index[can_parse]:
        current_smiles = raw.at[row_index, "smiles"]

        try:
            #处理SMILES，把SMILES转换为RDKit分子对象，返回None表示解析失败
            molecule = Chem.MolFromSmiles(current_smiles)
            if molecule is not None:
                canonical_smiles[row_index] = Chem.MolToSmiles(
                    molecule,
                    canonical=True,
                )
        except Exception:
            canonical_smiles[row_index] = ""

    canonical_series = pd.Series(
        canonical_smiles,
        index=raw.index,
        dtype="string",
    )

    invalid_smiles = can_parse & canonical_series.eq("")

    # 计算极端标签阈值：Q1 - 3*IQR 到 Q3 + 3*IQR
    q1 = exp_values.quantile(0.25)
    q3 = exp_values.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 3 * iqr
    upper_bound = q3 + 3 * iqr
    #利用三倍IQR（四分位距），找出极端离谱的数值，不容易误删正常但偏大或偏小的分子标签

    extreme_exp = (
        exp_values.notna()
        & (
            (exp_values < lower_bound)
            | (exp_values > upper_bound)
        )
    )

    # 重复项检查
    duplicate_id = raw["CMPD_CHEMBLID"].duplicated(keep=False)

    duplicate_smiles = (
        raw["smiles"].ne("")
        & raw["smiles"].duplicated(keep=False)
    )

    duplicate_canonical = (
        canonical_series.ne("")
        & canonical_series.duplicated(keep=False)
    )

    # 同一 canonical SMILES 对应多个不同标签
    canonical_targets = pd.DataFrame({
        "canonical_smiles": canonical_series,
        "exp": exp_values,
    })

    canonical_targets = canonical_targets[
        canonical_targets["exp"].notna()
        & canonical_targets["canonical_smiles"].ne("")
    ]

    target_counts = (
        canonical_targets
        .groupby("canonical_smiles")["exp"]
        .nunique()
    )

    conflict_canonical = target_counts[target_counts > 1].index
    label_conflict = canonical_series.isin(conflict_canonical)

    # 为每个问题样本记录原因
    issues = raw.copy()
    issues.insert(0, "csv_row", issues.index + 2)
    issues["smiles_length"] = smiles.str.len()
    issues["canonical_smiles"] = canonical_series
    issues["issue"] = ""

    def mark_issue(mask: pd.Series, reason: str) -> None:
        selected = issues.index[mask]
        issues.loc[selected, "issue"] = (
            issues.loc[selected, "issue"] + reason + "; "
        )

    mark_issue(empty_exp, "exp 为空")
    mark_issue(non_numeric_exp, "exp 不是数字")
    mark_issue(empty_smiles, "SMILES 为空")
    mark_issue(
        too_long_smiles,
        f"SMILES 长度超过 {MAX_SMILES_LENGTH}",
    )
    mark_issue(invalid_smiles, "SMILES 无法被 RDKit 解析")
    mark_issue(extreme_exp, "exp 为极端异常值")
    mark_issue(duplicate_id, "CHEMBL ID 重复")
    mark_issue(duplicate_smiles, "原始 SMILES 重复")
    mark_issue(duplicate_canonical, "规范化后 SMILES 重复")
    mark_issue(label_conflict, "同一 SMILES 对应不同标签")

    issue_rows = issues[issues["issue"].ne("")].copy()

    # 排除明显极端值后再统计目标分布
    reasonable_exp = exp_values[
        exp_values.notna() & ~extreme_exp
    ]

    if reasonable_exp.empty:
        raise ValueError("没有可用于统计的有效标签")

    duplicate_id_groups = int(
        (raw["CMPD_CHEMBLID"].value_counts() > 1).sum()
    )
    duplicate_smiles_groups = int(
        (
            raw.loc[raw["smiles"].ne(""), "smiles"]
            .value_counts() > 1
        ).sum()
    )
    duplicate_canonical_groups = int(
        (
            canonical_series[
                canonical_series.ne("")
            ].value_counts() > 1
        ).sum()
    )

    summary = [
        ("原始样本数", total_rows),
        ("列数", len(raw.columns)),
        ("exp 为空", int(empty_exp.sum())),
        ("exp 不是数字", int(non_numeric_exp.sum())),
        ("SMILES 为空", int(empty_smiles.sum())),
        ("SMILES 长度超过 512", int(too_long_smiles.sum())),
        ("其他无法解析的 SMILES", int(invalid_smiles.sum())),
        ("极端标签", int(extreme_exp.sum())),
        ("重复 CHEMBL ID 组数", duplicate_id_groups),
        ("重复原始 SMILES 组数", duplicate_smiles_groups),
        ("重复规范化 SMILES 组数", duplicate_canonical_groups),
        ("标签冲突的 SMILES 组数", len(conflict_canonical)),
    ]

    summary_table = "\n".join(
        f"| {name} | {value} |"
        for name, value in summary
    )

    extreme_values = ", ".join(
        str(value)
        for value in exp_values[extreme_exp].tolist()
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    issue_csv = REPORT_DIR / "data_audit_rows.csv"
    #将问题样本写入CSV文件，方便后续分析
    issue_rows.to_csv(
        issue_csv,
        index=False,
        encoding="utf-8-sig",
    )

    report_path = REPORT_DIR / "data_audit.md"
    report = f"""# 数据集检查报告

## 基本信息

| 检查项 | 数量 |
|---|---:|
{summary_table}

## 标签统计

以下统计已经排除明显极端值：

| 指标 | 数值 |
|---|---:|
| 有效样本数 | {len(reasonable_exp)} |
| 最小值 | {reasonable_exp.min():.3f} |
| 25% 分位数 | {reasonable_exp.quantile(0.25):.3f} |
| 中位数 | {reasonable_exp.median():.3f} |
| 均值 | {reasonable_exp.mean():.3f} |
| 75% 分位数 | {reasonable_exp.quantile(0.75):.3f} |
| 最大值 | {reasonable_exp.max():.3f} |
| 标准差 | {reasonable_exp.std():.3f} |

## 异常标签判断规则

使用三倍四分位距规则：

- Q1 = {q1:.3f}
- Q3 = {q3:.3f}
- IQR = {iqr:.3f}
- 正常范围 = [{lower_bound:.3f}, {upper_bound:.3f}]

检测到的极端标签：{extreme_values}

## 问题样本

问题样本总数：{len(issue_rows)}

逐行原因保存在 `data_audit_rows.csv`。

注意：本阶段只检查问题，不删除数据。具体清洗规则将在下一阶段执行并记录。
"""

    report_path.write_text(report, encoding="utf-8")

    print("数据检查完成")
    for name, value in summary:
        print(f"{name}: {value}")
    print(f"报告文件: {report_path}")
    print(f"问题样本表: {issue_csv}")


if __name__ == "__main__":
    main()