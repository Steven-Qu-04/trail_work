#创建清洗脚本

import json
import random

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from data_utils import (
    DATA_DIR,
    MAX_SMILES_LENGTH,
    REPORT_DIR,
    load_raw_data,
)


RDLogger.DisableLog("rdApp.*")

RANDOM_SEED = 42
SPLIT_RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}


def scaffold_split(
    data: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """按 scaffold 分组，并分配到 train、val 和 test。"""
    data = data.reset_index(drop=True).copy()

    # groupby.indices 返回每一组在 DataFrame 中的整数位置
    groups = [
        (scaffold, list(positions))
        for scaffold, positions in data.groupby(
            "scaffold_group",
            sort=False,
        ).indices.items()
    ]

    # 固定随机种子，保证每次得到相同划分
    random.Random(seed).shuffle(groups)

    target_sizes = {
        split_name: int(len(data) * ratio)
        for split_name, ratio in SPLIT_RATIOS.items()
    }

    split_positions = {
        "train": [],
        "val": [],
        "test": [],
    }

    # 每次将当前 scaffold 分配给“离目标比例最远”的集合
    for _, positions in groups:
        split_name = min(
            SPLIT_RATIOS,
            key=lambda name: (
                len(split_positions[name]) / target_sizes[name]
            ),
        )
        split_positions[split_name].extend(positions)

    split_labels = [""] * len(data)

    for split_name, positions in split_positions.items():
        for position in positions:
            split_labels[position] = split_name

    data["split"] = split_labels
    return data


def main() -> None:
    raw = load_raw_data()
    raw.insert(0, "source_row", raw.index + 2)

    cleaning_log = [
        ("原始数据", len(raw)),
    ]

    # 1. 转换目标标签
    #正常数值被转换，空值和 definately_wrong变成NaN
    #下一步只保留非NAN标签
    exp_values = pd.to_numeric(raw["exp"], errors="coerce")
    numeric_mask = exp_values.notna()

    data = raw.loc[numeric_mask].copy().reset_index(drop=True)
    data["exp"] = exp_values.loc[numeric_mask].to_numpy()

    cleaning_log.append(("保留数字标签后", len(data)))

    # 2. 使用三倍 IQR 规则删除极端标签
    # 找出极端离群值，保留正常的偏大或偏小的分子
    q1 = exp_values.quantile(0.25)
    q3 = exp_values.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 3 * iqr
    upper_bound = q3 + 3 * iqr

    normal_exp = (
        (data["exp"] >= lower_bound)
        & (data["exp"] <= upper_bound)
    )

    outlier_count = int((~normal_exp).sum())
    data = data.loc[normal_exp].copy().reset_index(drop=True)

    cleaning_log.append(("删除极端标签后", len(data)))

    # 3. 过滤空 SMILES 和异常超长 SMILES
    valid_length = (
        data["smiles"].ne("")
        & (data["smiles"].str.len() <= MAX_SMILES_LENGTH)
    )
    #两个长度异常的SMILES被过滤掉，不再送入RDKit

    invalid_length_count = int((~valid_length).sum())
    data = data.loc[valid_length].copy().reset_index(drop=True)

    cleaning_log.append(("过滤 SMILES 长度后", len(data)))

    # 4. 用 RDKit 解析并生成 canonical SMILES
    parsed_molecules = []
    canonical_smiles = []
    parse_success = []

    for current_smiles in data["smiles"]:
        molecule = Chem.MolFromSmiles(current_smiles)

        if molecule is None:
            parsed_molecules.append(None)
            canonical_smiles.append("")
            parse_success.append(False)
            continue

        parsed_molecules.append(molecule)
        canonical_smiles.append(
            Chem.MolToSmiles(molecule, canonical=True)
        )
        #同一个分子可能会有不同字符串写法，规范化后，他们变成同一个字符串，便于去重
        parse_success.append(True)

    parse_success = pd.Series(
        parse_success,
        index=data.index,
    )

    parse_failure_count = int((~parse_success).sum())

    data = data.loc[parse_success].copy().reset_index(drop=True)
    data["canonical_smiles"] = [
        value
        for value, keep in zip(canonical_smiles, parse_success)
        if keep
    ]

    cleaning_log.append(("成功解析 SMILES 后", len(data)))

    # 5. 同一结构对应多个不同标签时，整组删除
    #如果同一个canonical SMILES对应多个不同标签，无法确定哪个标签正确，需要删除整个冲突组
    target_counts = (
        data.groupby("canonical_smiles")["exp"]
        .nunique()
    )

    conflict_scaffolds = target_counts[
        target_counts > 1
    ].index

    conflict_mask = data["canonical_smiles"].isin(
        conflict_scaffolds
    )

    conflict_group_count = len(conflict_scaffolds)
    conflict_row_count = int(conflict_mask.sum())

    data = data.loc[~conflict_mask].copy().reset_index(drop=True)

    cleaning_log.append(("删除标签冲突后", len(data)))

    # 6. 相同 canonical SMILES 且标签一致时，只保留一条
    before_deduplication = len(data)

    data = (
        data
        .drop_duplicates(
            subset="canonical_smiles",
            keep="first",
        )
        .reset_index(drop=True)
    )
    #对于结构相同、标签也相同的重复样本，只保留第一条

    duplicate_removed_count = before_deduplication - len(data)

    cleaning_log.append(("规范化去重后", len(data)))

    # 7. 为每个分子计算 Murcko scaffold
    #scaffolf是分子核心骨架，同一scaffold的分子会被放入同一个集合，避免训练集合测试集出现非常相似的骨架，使测试结果更能反映模型对全新分子的泛化能力。
    data["scaffold"] = [
        MurckoScaffold.MurckoScaffoldSmiles(
            smiles=current_smiles,
            includeChirality=False,
        )
        for current_smiles in data["canonical_smiles"]
    ]

    # 无环分子没有 Murcko scaffold，单独按照分子结构分组
    data["scaffold_group"] = [
        scaffold
        if scaffold
        else f"ACYCLIC:{current_smiles}"
        for scaffold, current_smiles in zip(
            data["scaffold"],
            data["canonical_smiles"],
        )
    ]

    # 8. scaffold split
    data = scaffold_split(data, seed=RANDOM_SEED)

    # 9. 防止数据泄漏
    train_smiles = set(
        data.loc[data["split"] == "train", "canonical_smiles"]
    )
    val_smiles = set(
        data.loc[data["split"] == "val", "canonical_smiles"]
    )
    test_smiles = set(
        data.loc[data["split"] == "test", "canonical_smiles"]
    )

    assert train_smiles.isdisjoint(val_smiles)
    assert train_smiles.isdisjoint(test_smiles)
    assert val_smiles.isdisjoint(test_smiles)

    train_scaffolds = set(
        data.loc[data["split"] == "train", "scaffold_group"]
    )
    val_scaffolds = set(
        data.loc[data["split"] == "val", "scaffold_group"]
    )
    test_scaffolds = set(
        data.loc[data["split"] == "test", "scaffold_group"]
    )

    assert train_scaffolds.isdisjoint(val_scaffolds)
    assert train_scaffolds.isdisjoint(test_scaffolds)
    assert val_scaffolds.isdisjoint(test_scaffolds)
    #保证两个集合没有交集，如果训练集合测试集包含同一个分子，程序会立马停止

    # 10. 保存数据
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    clean_path = DATA_DIR / "clean_dataset.csv"
    data.to_csv(
        clean_path,
        index=False,
        encoding="utf-8-sig",
    )

    split_counts = data["split"].value_counts().to_dict()

    for split_name in ("train", "val", "test"):
        split_data = data.loc[
            data["split"] == split_name
        ].copy()

        output_name = (
            "local_test.csv"
            if split_name == "test"
            else f"{split_name}.csv"
        )

        split_data.to_csv(
            DATA_DIR / output_name,
            index=False,
            encoding="utf-8-sig",
        )

    # 11. 保存划分元数据
    metadata = {
        "random_seed": RANDOM_SEED,
        "split_ratios": SPLIT_RATIOS,
        "split_counts": split_counts,
        "target_bounds": {
            "lower": float(lower_bound),
            "upper": float(upper_bound),
        },
        "cleaning": dict(cleaning_log),
        "removed": {
            "outliers": outlier_count,
            "invalid_smiles_length": invalid_length_count,
            "rdkit_parse_failures": parse_failure_count,
            "label_conflict_rows": conflict_row_count,
            "duplicates": duplicate_removed_count,
        },
        "conflict_groups": conflict_group_count,
        "scaffold_groups": int(
            data["scaffold_group"].nunique()
        ),
        "acyclic_molecules": int(
            data["scaffold"].eq("").sum()
        ),
    }

    metadata_path = DATA_DIR / "split_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 12. 生成 Markdown 报告
    cleaning_lines = "\n".join(
        f"| {name} | {count} |"
        for name, count in cleaning_log
    )

    split_lines = "\n".join(
        f"| {name} | {split_counts.get(name, 0)} |"
        for name in ("train", "val", "test")
    )

    report = f"""# 数据清洗与划分报告

## 清洗过程

| 阶段 | 样本数 |
|---|---:|
{cleaning_lines}

## 删除和合并统计

| 项目 | 数量 |
|---|---:|
| 极端标签 | {outlier_count} |
| 空或超长 SMILES | {invalid_length_count} |
| RDKit 解析失败 | {parse_failure_count} |
| 标签冲突组数 | {conflict_group_count} |
| 标签冲突行数 | {conflict_row_count} |
| 标签一致的重复样本 | {duplicate_removed_count} |

## Scaffold 划分

| 数据集合 | 样本数 |
|---|---:|
{split_lines}

- 随机种子：{RANDOM_SEED}
- 训练比例：70%
- 验证比例：15%
- 测试比例：15%
- Scaffold 组数：{data["scaffold_group"].nunique()}
- 无环分子数：{data["scaffold"].eq("").sum()}

## 防泄漏检查

以下集合交集均为空：

- 训练集与验证集分子
- 训练集与测试集分子
- 验证集与测试集分子
- 三个集合的 scaffold

## 输出文件

- data/clean_dataset.csv
- data/train.csv
- data/val.csv
- data/local_test.csv
- data/split_metadata.json
"""

    report_path = REPORT_DIR / "split_report.md"
    report_path.write_text(report, encoding="utf-8")

    print("数据清洗与划分完成")
    for name, count in cleaning_log:
        print(f"{name}: {count}")
    print(f"最终样本数: {len(data)}")
    print(f"训练集: {split_counts.get('train', 0)}")
    print(f"验证集: {split_counts.get('val', 0)}")
    print(f"测试集: {split_counts.get('test', 0)}")
    print(f"划分报告: {report_path}")


if __name__ == "__main__":
    main()