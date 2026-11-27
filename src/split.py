"""Create a reproducible Murcko-scaffold split for model evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

REQUIRED_COLUMNS = ("CMPD_CHEMBLID", "exp", "smiles")
SPLIT_NAMES = ("train", "valid", "test")
SPLIT_FILE_NAMES = {
    "train": "train.csv",
    "valid": "valid.csv",
    "test": "test.csv",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _numeric_stats(values: pd.Series) -> dict[str, float | int | None]:
    numeric = pd.to_numeric(values, errors="coerce")
    valid = numeric.dropna()
    if valid.empty:
        return {
            "count": 0,
            "missing": int(numeric.size),
            "mean": None,
            "std": None,
            "min": None,
            "median": None,
            "max": None,
        }
    return {
        "count": int(valid.size),
        "missing": int(numeric.size - valid.size),
        "mean": float(valid.mean()),
        "std": float(valid.std(ddof=1)) if valid.size > 1 else 0.0,
        "min": float(valid.min()),
        "median": float(valid.median()),
        "max": float(valid.max()),
    }


def _scaffold_from_smiles(
    smiles: str, *, include_chirality: bool
) -> tuple[str, str]:
    """Return (Murcko scaffold, grouping key).

    Acyclic molecules have an empty Murcko scaffold. Grouping all acyclic
    molecules together would be arbitrary, so each acyclic molecule uses its
    complete canonical structure as a conservative pseudo-scaffold.
    """

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"RDKit could not parse cleaned SMILES: {smiles}")
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(
        mol=molecule,
        includeChirality=include_chirality,
    )
    grouping_key = scaffold if scaffold else f"ACYCLIC:{smiles}"
    return scaffold, grouping_key


def _target_group_assignment(
    group_sizes: dict[str, int],
    fractions: dict[str, float],
    *,
    total_rows: int,
    seed: int,
) -> dict[str, str]:
    """Assign whole scaffold groups with deterministic target balancing."""

    tie_break_rng = random.Random(seed)
    tie_ranks = {key: tie_break_rng.random() for key in group_sizes}
    ordered_groups = sorted(
        group_sizes.items(),
        key=lambda item: (-item[1], tie_ranks[item[0]], item[0]),
    )

    targets = {name: fractions[name] * total_rows for name in SPLIT_NAMES}
    assigned = {name: 0 for name in SPLIT_NAMES}
    group_to_split: dict[str, str] = {}

    for key, group_size in ordered_groups:
        # Prefer the split with the largest remaining row budget. Assigning
        # whole groups can slightly overfill a target, but no group is split.
        split_name = max(
            SPLIT_NAMES,
            key=lambda name: (
                targets[name] - assigned[name],
                -SPLIT_NAMES.index(name),
            ),
        )
        group_to_split[key] = split_name
        assigned[split_name] += group_size

    return group_to_split


def _write_markdown_report(path: Path, summary: dict[str, Any]) -> None:
    split_stats = summary["splits"]
    checks = summary["checks"]
    scaffold_stats = summary["scaffold_audit"]

    lines = [
        "# 阶段二：Murcko 骨架数据划分报告",
        "",
        "本报告由 `src/split.py` 自动生成。阶段一的清洗数据没有被覆盖。",
        "",
        "## 划分设置",
        "",
        f"- 随机种子：`{summary['settings']['seed']}`",
        f"- 训练集比例：`{summary['settings']['train_fraction']}`",
        f"- 验证集比例：`{summary['settings']['valid_fraction']}`",
        f"- 测试集比例：`{summary['settings']['test_fraction']}`",
        f"- 骨架是否包含手性：`{summary['settings']['include_chirality']}`",
        "",
        "## 样本划分",
        "",
        "| 数据集 | 行数 | 比例 | 骨架组数 | 标签均值 | 标签标准差 | 最小值 | 中位数 | 最大值 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in SPLIT_NAMES:
        stats = split_stats[name]
        labels = stats["labels"]
        lines.append(
            f"| {name} | {stats['rows']} | {stats['fraction']:.2%} | "
            f"{stats['scaffold_groups']} | "
            f"{labels['mean']:.4f} | {labels['std']:.4f} | "
            f"{labels['min']:.4f} | {labels['median']:.4f} | "
            f"{labels['max']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 骨架统计",
            "",
            f"- 总分子数：{scaffold_stats['rows']}",
            f"- 非空 Murcko 骨架数：{scaffold_stats['unique_murcko_scaffolds']}",
            f"- 实际分组键数量：{scaffold_stats['grouping_groups']}",
            f"- 无环分子数：{scaffold_stats['acyclic_molecules']}",
            f"- 最大骨架组大小：{scaffold_stats['largest_group_size']}",
            "",
            "无环分子的 Murcko 骨架为空。为保证每组分子有一个明确的"
            "结构分组，本项目将每个无环分子的完整 canonical SMILES 作为"
            "伪骨架键。",
            "",
            "## 泄漏检查",
            "",
            "| 检查项 | 结果 |",
            "|---|---|",
            f"| 每行恰好属于一个数据集 | {'通过' if checks['each_row_assigned_once'] else '失败'} |",
            f"| 三个数据集行数之和等于输入行数 | {'通过' if checks['row_count_matches'] else '失败'} |",
            f"| 三个数据集之间没有骨架分组泄漏 | {'通过' if checks['no_scaffold_leakage'] else '失败'} |",
            f"| 清洗数据中没有重复 SMILES | {'通过' if checks['no_duplicate_smiles'] else '失败'} |",
            f"| 所有 SMILES 均能解析并生成规范形式 | {'通过' if checks['all_smiles_canonical'] else '失败'} |",
            "",
            "## 输出文件",
            "",
            "- `train.csv`、`valid.csv`、`test.csv`：只含原始三列的数据子集；",
            "- `split_assignments.csv`：逐分子划分及骨架信息；",
            "- `scaffold_groups.csv`：每个骨架组的行数、骨架和所属数据集；",
            "- `data_split.json`：机器可读完整摘要；",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def create_scaffold_split(
    input_path: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    train_fraction: float = 0.70,
    valid_fraction: float = 0.15,
    include_chirality: bool = False,
) -> dict[str, Any]:
    """Create and validate a Murcko-scaffold train/valid/test split."""

    if not (0.0 < train_fraction < 1.0):
        raise ValueError("train_fraction must be between 0 and 1.")
    if not (0.0 < valid_fraction < 1.0):
        raise ValueError("valid_fraction must be between 0 and 1.")
    test_fraction = round(1.0 - train_fraction - valid_fraction, 12)
    if not (0.0 < test_fraction < 1.0):
        raise ValueError("train_fraction + valid_fraction must be less than 1.")

    input_path = input_path.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(input_path)
    missing_required = [
        column for column in REQUIRED_COLUMNS if column not in data.columns
    ]
    if missing_required:
        raise ValueError(f"Missing required columns: {missing_required}")
    if data[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Input contains missing values.")
    if data["smiles"].duplicated().any():
        raise ValueError("Input contains duplicate SMILES; run phase one first.")
    if not pd.api.types.is_numeric_dtype(data["exp"]):
        raise ValueError("The exp column must already be numeric.")

    assignments = data[list(REQUIRED_COLUMNS)].copy()
    assignments.insert(0, "cleaned_row", range(2, len(assignments) + 2))
    scaffold_rows: list[tuple[str, str]] = []
    canonical_smiles: list[str] = []
    for smiles in assignments["smiles"]:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"Invalid cleaned SMILES: {smiles}")
        canonical = Chem.MolToSmiles(
            molecule,
            canonical=True,
            isomericSmiles=True,
        )
        canonical_smiles.append(canonical)
        scaffold_rows.append(
            _scaffold_from_smiles(
                smiles,
                include_chirality=include_chirality,
            )
        )

    assignments["murcko_scaffold"] = [item[0] for item in scaffold_rows]
    assignments["scaffold_group_key"] = [item[1] for item in scaffold_rows]

    group_sizes = (
        assignments.groupby("scaffold_group_key", sort=False)
        .size()
        .astype(int)
        .to_dict()
    )
    fractions = {
        "train": train_fraction,
        "valid": valid_fraction,
        "test": test_fraction,
    }
    group_to_split = _target_group_assignment(
        group_sizes,
        fractions,
        total_rows=len(assignments),
        seed=seed,
    )
    assignments["split"] = assignments["scaffold_group_key"].map(group_to_split)

    if assignments["split"].isna().any():
        raise AssertionError("At least one row did not receive a dataset split.")

    split_stats: dict[str, dict[str, Any]] = {}
    for name in SPLIT_NAMES:
        subset = assignments[assignments["split"].eq(name)]
        split_stats[name] = {
            "rows": int(len(subset)),
            "fraction": float(len(subset) / len(assignments)),
            "scaffold_groups": int(subset["scaffold_group_key"].nunique()),
            "labels": _numeric_stats(subset["exp"]),
        }

    scaffold_sets = {
        name: set(
            assignments.loc[
                assignments["split"].eq(name), "scaffold_group_key"
            ].tolist()
        )
        for name in SPLIT_NAMES
    }
    no_scaffold_leakage = (
        scaffold_sets["train"].isdisjoint(scaffold_sets["valid"])
        and scaffold_sets["train"].isdisjoint(scaffold_sets["test"])
        and scaffold_sets["valid"].isdisjoint(scaffold_sets["test"])
    )
    canonical_matches = all(
        Chem.MolToSmiles(
            Chem.MolFromSmiles(smiles),
            canonical=True,
            isomericSmiles=True,
        )
        == canonical
        for smiles, canonical in zip(
            assignments["smiles"], canonical_smiles, strict=True
        )
    )
    checks = {
        "each_row_assigned_once": bool(
            assignments["split"].isin(SPLIT_NAMES).all()
        ),
        "row_count_matches": bool(
            sum(stats["rows"] for stats in split_stats.values()) == len(data)
        ),
        "no_scaffold_leakage": no_scaffold_leakage,
        "no_duplicate_smiles": bool(not assignments["smiles"].duplicated().any()),
        "all_smiles_canonical": bool(canonical_matches),
    }
    if not all(checks.values()):
        raise AssertionError(f"Split validation failed: {checks}")

    scaffold_groups = (
        assignments.groupby("scaffold_group_key", sort=False)
        .agg(
            murcko_scaffold=("murcko_scaffold", "first"),
            split=("split", "first"),
            rows=("CMPD_CHEMBLID", "size"),
            compound_ids=("CMPD_CHEMBLID", lambda values: ";".join(values)),
        )
        .reset_index()
        .sort_values(["split", "rows"], ascending=[True, False])
    )

    assignments.to_csv(
        output_dir / "split_assignments.csv", index=False, encoding="utf-8"
    )
    scaffold_groups.to_csv(
        output_dir / "scaffold_groups.csv", index=False, encoding="utf-8"
    )
    for name in SPLIT_NAMES:
        subset = assignments.loc[
            assignments["split"].eq(name), list(REQUIRED_COLUMNS)
        ]
        subset.to_csv(output_dir / SPLIT_FILE_NAMES[name], index=False)

    largest_group_size = max(group_sizes.values())
    largest_group_key = max(group_sizes, key=group_sizes.get)
    summary: dict[str, Any] = {
        "input": {
            "path": str(input_path),
            "sha256": _sha256(input_path),
            "rows": int(len(data)),
            "columns": data.columns.tolist(),
        },
        "settings": {
            "seed": seed,
            "train_fraction": train_fraction,
            "valid_fraction": valid_fraction,
            "test_fraction": test_fraction,
            "include_chirality": include_chirality,
            "acyclic_grouping": "full canonical SMILES pseudo-scaffold",
        },
        "scaffold_audit": {
            "rows": int(len(assignments)),
            "unique_murcko_scaffolds": int(
                assignments.loc[
                    assignments["murcko_scaffold"].ne(""), "murcko_scaffold"
                ].nunique()
            ),
            "grouping_groups": int(len(group_sizes)),
            "acyclic_molecules": int(
                assignments["murcko_scaffold"].eq("").sum()
            ),
            "largest_group_size": int(largest_group_size),
            "largest_group_key": largest_group_key,
        },
        "splits": split_stats,
        "checks": checks,
    }
    (output_dir / "data_split.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _write_markdown_report(output_dir / "data_split.md", summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=project_root / "outputs" / "phase1" / "cleaned.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "outputs" / "phase2",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--valid-fraction", type=float, default=0.15)
    parser.add_argument("--include-chirality", action="store_true")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    summary = create_scaffold_split(
        args.input,
        args.output_dir,
        seed=args.seed,
        train_fraction=args.train_fraction,
        valid_fraction=args.valid_fraction,
        include_chirality=args.include_chirality,
    )
    counts = ", ".join(
        f"{name}={summary['splits'][name]['rows']}" for name in SPLIT_NAMES
    )
    print(f"Scaffold split complete: {counts}.")
    print(f"All leakage checks passed: {all(summary['checks'].values())}.")
    print(f"Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
