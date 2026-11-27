"""Audit, clean, and canonicalize the Lipophilicity dataset.

The script deliberately keeps the original CSV unchanged. It writes a
row-level audit table, a machine-readable summary, a human-readable report,
and a cleaned dataset whose ``smiles`` column contains canonical SMILES.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rdkit
import yaml
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

REQUIRED_COLUMNS = ("CMPD_CHEMBLID", "exp", "smiles")
CHEMBL_ID_PATTERN = re.compile(r"^CHEMBL\d+$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _add_reason(reasons: list[str], reason: str) -> None:
    if reason not in reasons:
        reasons.append(reason)


def _numeric_stats(series: pd.Series) -> dict[str, float | int] | None:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return None
    quantiles = values.quantile([0.25, 0.5, 0.75])
    return {
        "count": int(values.size),
        "missing": int(series.size - values.size),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "min": float(values.min()),
        "q1": float(quantiles.loc[0.25]),
        "median": float(quantiles.loc[0.5]),
        "q3": float(quantiles.loc[0.75]),
        "max": float(values.max()),
    }


def _column_audit(raw: pd.DataFrame) -> dict[str, dict[str, Any]]:
    audit: dict[str, dict[str, Any]] = {}
    for column in raw.columns:
        values_as_text = raw[column].fillna("").astype(str)
        stripped = values_as_text.str.strip()
        nonblank = stripped[stripped.ne("")]
        lengths = nonblank.str.len()
        audit[column] = {
            "dtype_as_read": str(raw[column].dtype),
            "blank": int(stripped.eq("").sum()),
            "unique_nonblank": int(nonblank.nunique()),
            "min_length_nonblank": int(lengths.min()) if not lengths.empty else 0,
            "max_length_nonblank": int(lengths.max()) if not lengths.empty else 0,
        }
    return audit


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_markdown_report(path: Path, summary: dict[str, Any]) -> None:
    pipeline = summary["pipeline"]
    labels = summary["label_audit"]
    duplicates = summary["duplicates"]
    smiles = summary["smiles_audit"]
    removal_counts = summary["removal_reason_counts"]
    conflict_groups = summary["canonical_conflict_groups"]

    lines = [
        "# 阶段一：数据审计与预处理报告",
        "",
        "本报告由 `src/preprocess.py` 自动生成，原始 CSV 未被覆盖。",
        "",
        "## 总体结果",
        "",
        "| 项目 | 数值 |",
        "|---|---:|",
        f"| 输入行数 | {pipeline['input_rows']} |",
        f"| 保留行数 | {pipeline['kept_rows']} |",
        f"| 删除行数 | {pipeline['removed_rows']} |",
        f"| 原始完全重复行 | {duplicates['exact_duplicate_rows']} |",
        f"| 规范化后同标签重复并归并行 | "
        f"{duplicates['canonical_same_label_collapsed_rows']} |",
        f"| 规范化后标签冲突组 | {duplicates['canonical_conflict_groups']} |",
        f"| 因标签冲突排除的行 | {duplicates['canonical_conflict_rows']} |",
        f"| RDKit 解析失败 | {smiles['rdkit_parse_failed']} |",
        f"| 超长 SMILES | {smiles['too_long']} |",
        "",
        "## 标签统计",
        "",
        "| 数据 | 数量 | 均值 | 标准差 | 最小值 | 中位数 | 最大值 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, key in (("清洗前", "raw"), ("清洗后", "clean")):
        stats = labels[key]
        lines.append(
            f"| {name} | {stats['count']} | {stats['mean']:.4f} | "
            f"{stats['std']:.4f} | {stats['min']:.4f} | "
            f"{stats['median']:.4f} | {stats['max']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 删除原因",
            "",
            "| 原因 | 行数 |",
            "|---|---:|",
        ]
    )
    for reason, count in sorted(
        removal_counts.items(), key=lambda item: (-item[1], item[0])
    ):
        lines.append(f"| `{reason}` | {count} |")

    lines.extend(
        [
            "",
            "## 规范化后标签冲突",
            "",
            "同一规范化 SMILES 存在不同标签时，无法判断哪个标签可靠，"
            "因此该组样本全部排除出监督训练数据。",
            "",
            "| SMILES | ID 和标签 |",
            "|---|---|",
        ]
    )
    for group in conflict_groups:
        pairs = ", ".join(
            f"{compound_id}: {label}"
            for compound_id, label in zip(
                group["compound_ids"], group["labels"], strict=True
            )
        )
        escaped_smiles = group["canonical_smiles"].replace("|", "\\|")
        lines.append(f"| `{escaped_smiles}` | {pairs} |")

    id_audit = summary["id_audit"]
    lines.extend(
        [
            "",
            "## ID 检查",
            "",
            f"- 符合 `CHEMBL` 后接数字格式的 ID：{id_audit['valid_format']} 行；",
            f"- 不符合该格式的 ID：{id_audit['invalid_format']} 行；",
            "- ID 仅用于追踪和审计，不作为模型特征；",
            "- 非标准 ID 不会被当作分子真实性或标签可靠性的唯一证据。",
            "",
            "## 输出文件",
            "",
            "- `cleaned.csv`：清洗后的标准三列数据，`smiles` 已规范化；",
            "- `record_audit.csv`：逐行审计结果；",
            "- `excluded_records.csv`：被排除记录及原因；",
            "- `conflict_groups.csv`：规范化后标签冲突明细；",
            "- `label_distribution.csv`：清洗后标签分布；",
            "- `data_audit.json`：完整机器可读摘要。",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_preprocessing(
    input_path: Path,
    output_dir: Path,
    *,
    max_smiles_length: int = 512,
    max_heavy_atoms: int = 200,
    label_min: float = -3.0,
    label_max: float = 6.0,
) -> dict[str, Any]:
    """Run the complete phase-one audit and return the summary."""

    input_path = input_path.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Reading all columns as strings preserves blank values and malformed text
    # until they can be explicitly audited.
    raw = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    missing_required = [
        column for column in REQUIRED_COLUMNS if column not in raw.columns
    ]
    if missing_required:
        raise ValueError(f"Missing required columns: {missing_required}")

    unexpected_columns = [
        column for column in raw.columns if column not in REQUIRED_COLUMNS
    ]
    raw_exact_duplicate_mask = raw.duplicated(
        subset=list(REQUIRED_COLUMNS), keep="first"
    )

    records: list[dict[str, Any]] = []
    for row_index, row in raw.iterrows():
        reasons: list[str] = []
        compound_id = row["CMPD_CHEMBLID"].strip()
        exp_raw = row["exp"].strip()
        smiles = row["smiles"].strip()
        id_valid = bool(CHEMBL_ID_PATTERN.fullmatch(compound_id))

        exp_numeric: float | None = None
        if exp_raw == "":
            _add_reason(reasons, "label_blank")
        else:
            try:
                candidate = float(exp_raw)
            except ValueError:
                _add_reason(reasons, "label_non_numeric")
            else:
                if not math.isfinite(candidate):
                    _add_reason(reasons, "label_non_finite")
                else:
                    exp_numeric = candidate
                    if candidate < label_min or candidate > label_max:
                        _add_reason(reasons, "label_out_of_domain_range")

        canonical_smiles = ""
        heavy_atoms: int | None = None
        if smiles == "":
            _add_reason(reasons, "smiles_blank")
        elif len(smiles) > max_smiles_length:
            _add_reason(reasons, "smiles_too_long")
        else:
            try:
                molecule = Chem.MolFromSmiles(smiles)
            except Exception:
                molecule = None
            if molecule is None:
                _add_reason(reasons, "smiles_rdkit_parse_failed")
            else:
                heavy_atoms = int(molecule.GetNumHeavyAtoms())
                if heavy_atoms > max_heavy_atoms:
                    _add_reason(reasons, "molecule_too_large")
                try:
                    canonical_smiles = Chem.MolToSmiles(
                        molecule,
                        canonical=True,
                        isomericSmiles=True,
                    )
                except Exception:
                    canonical_smiles = ""
                if canonical_smiles == "":
                    _add_reason(reasons, "smiles_canonicalization_failed")

        if bool(raw_exact_duplicate_mask.iloc[row_index]) and not reasons:
            _add_reason(reasons, "duplicate_exact_input")

        records.append(
            {
                "source_row": int(row_index) + 2,
                "CMPD_CHEMBLID": compound_id,
                "exp_raw": exp_raw,
                "smiles": smiles,
                "id_valid": id_valid,
                "exp_numeric": exp_numeric,
                "canonical_smiles": canonical_smiles,
                "heavy_atoms": heavy_atoms,
                "reasons": reasons,
            }
        )

    audit = pd.DataFrame(records)

    # Canonical duplicates can only be assessed among rows that have already
    # passed the independent record-level checks.
    eligible_mask = audit["reasons"].map(len).eq(0)
    canonical_same_label_collapsed = 0
    canonical_conflict_details: list[dict[str, Any]] = []

    for canonical_smiles, group in audit[eligible_mask].groupby(
        "canonical_smiles", sort=False
    ):
        labels = sorted({round(float(value), 10) for value in group["exp_numeric"]})
        indices = list(group.index)
        if len(labels) > 1:
            for index in indices:
                _add_reason(
                    audit.at[index, "reasons"],
                    "conflicting_labels_same_canonical_smiles",
                )
            canonical_conflict_details.append(
                {
                    "canonical_smiles": canonical_smiles,
                    "compound_ids": group["CMPD_CHEMBLID"].tolist(),
                    "labels": [
                        float(value) for value in group["exp_numeric"].tolist()
                    ],
                    "source_rows": [int(value) for value in group["source_row"].tolist()],
                }
            )
        elif len(indices) > 1:
            for index in indices[1:]:
                _add_reason(
                    audit.at[index, "reasons"],
                    "duplicate_canonical_smiles_same_label",
                )
                canonical_same_label_collapsed += 1

    audit["kept"] = audit["reasons"].map(len).eq(0)
    audit["reject_reasons"] = audit["reasons"].map(";".join)
    audit = audit.drop(columns=["reasons"])

    kept = audit[audit["kept"]].copy()
    cleaned = kept[
        ["CMPD_CHEMBLID", "exp_numeric", "canonical_smiles"]
    ].rename(columns={"exp_numeric": "exp", "canonical_smiles": "smiles"})
    cleaned["exp"] = cleaned["exp"].astype(float)

    if cleaned["smiles"].duplicated().any():
        raise AssertionError("Cleaned data still contains duplicate canonical SMILES.")

    excluded = audit[~audit["kept"]].copy()
    conflict_rows = [
        row
        for group in canonical_conflict_details
        for row in group["source_rows"]
    ]
    conflict_frame = audit[audit["source_row"].isin(conflict_rows)][
        [
            "source_row",
            "CMPD_CHEMBLID",
            "exp_numeric",
            "canonical_smiles",
            "reject_reasons",
        ]
    ]

    raw_label_values = pd.to_numeric(raw["exp"], errors="coerce")
    clean_label_values = cleaned["exp"]
    reason_counts = Counter(
        reason
        for reasons in excluded["reject_reasons"]
        for reason in str(reasons).split(";")
        if reason
    )

    parsed_heavy_atoms = audit["heavy_atoms"].dropna()
    smiles_audit = {
        "blank": int((audit["smiles"].str.strip() == "").sum()),
        "too_long": int(
            audit["reject_reasons"].str.contains("smiles_too_long", regex=False).sum()
        ),
        "rdkit_parse_failed": int(
            audit["reject_reasons"]
            .str.contains("smiles_rdkit_parse_failed", regex=False)
            .sum()
        ),
        "canonicalization_failed": int(
            audit["reject_reasons"]
            .str.contains("smiles_canonicalization_failed", regex=False)
            .sum()
        ),
        "too_many_heavy_atoms": int(
            audit["reject_reasons"]
            .str.contains("molecule_too_large", regex=False)
            .sum()
        ),
        "heavy_atom_min": (
            int(parsed_heavy_atoms.min()) if not parsed_heavy_atoms.empty else None
        ),
        "heavy_atom_median": (
            float(parsed_heavy_atoms.median())
            if not parsed_heavy_atoms.empty
            else None
        ),
        "heavy_atom_max": (
            int(parsed_heavy_atoms.max()) if not parsed_heavy_atoms.empty else None
        ),
    }

    invalid_id_rows = audit[~audit["id_valid"]][
        ["source_row", "CMPD_CHEMBLID", "kept", "reject_reasons"]
    ]
    summary: dict[str, Any] = {
        "input": {
            "path": str(input_path),
            "sha256": _sha256(input_path),
            "rows": int(len(raw)),
            "columns": raw.columns.tolist(),
            "unexpected_columns": unexpected_columns,
        },
        "settings": {
            "max_smiles_length": max_smiles_length,
            "max_heavy_atoms": max_heavy_atoms,
            "label_min": label_min,
            "label_max": label_max,
        },
        "software": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "rdkit": rdkit.__version__,
            "pyyaml": yaml.__version__,
        },
        "column_audit": _column_audit(raw),
        "id_audit": {
            "pattern": CHEMBL_ID_PATTERN.pattern,
            "valid_format": int(audit["id_valid"].sum()),
            "invalid_format": int((~audit["id_valid"]).sum()),
            "invalid_records": invalid_id_rows.to_dict(orient="records"),
            "used_as_model_feature": False,
        },
        "label_audit": {
            "raw": _numeric_stats(raw_label_values),
            "clean": _numeric_stats(clean_label_values),
            "domain_filter": {
                "min": label_min,
                "max": label_max,
                "reason": "Domain plausibility check for measured logD values.",
            },
        },
        "smiles_audit": smiles_audit,
        "duplicates": {
            "exact_duplicate_rows": int(raw_exact_duplicate_mask.sum()),
            "raw_duplicate_id_rows": int(
                raw["CMPD_CHEMBLID"].duplicated(keep="first").sum()
            ),
            "raw_duplicate_smiles_rows": int(
                raw["smiles"].duplicated(keep="first").sum()
            ),
            "canonical_same_label_collapsed_rows": canonical_same_label_collapsed,
            "canonical_conflict_groups": len(canonical_conflict_details),
            "canonical_conflict_rows": int(len(conflict_frame)),
        },
        "canonical_conflict_groups": canonical_conflict_details,
        "removal_reason_counts": dict(sorted(reason_counts.items())),
        "pipeline": {
            "input_rows": int(len(raw)),
            "kept_rows": int(len(cleaned)),
            "removed_rows": int(len(excluded)),
        },
    }

    audit.to_csv(output_dir / "record_audit.csv", index=False, encoding="utf-8")
    excluded.to_csv(output_dir / "excluded_records.csv", index=False, encoding="utf-8")
    conflict_frame.to_csv(
        output_dir / "conflict_groups.csv", index=False, encoding="utf-8"
    )
    cleaned.to_csv(output_dir / "cleaned.csv", index=False, encoding="utf-8")

    bin_edges = np.linspace(
        float(clean_label_values.min()),
        float(clean_label_values.max()),
        num=21,
    )
    counts, edges = np.histogram(clean_label_values.to_numpy(), bins=bin_edges)
    pd.DataFrame(
        {
            "bin_left": edges[:-1],
            "bin_right": edges[1:],
            "count": counts,
        }
    ).to_csv(output_dir / "label_distribution.csv", index=False)

    _write_json(output_dir / "data_audit.json", summary)
    _write_markdown_report(output_dir / "data_audit.md", summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=project_root / "Lipophilicity.csv",
        help="Input CSV path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "outputs" / "phase1",
        help="Directory for audit and cleaned data outputs.",
    )
    parser.add_argument("--max-smiles-length", type=int, default=512)
    parser.add_argument("--max-heavy-atoms", type=int, default=200)
    parser.add_argument("--label-min", type=float, default=-3.0)
    parser.add_argument("--label-max", type=float, default=6.0)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    summary = run_preprocessing(
        args.input,
        args.output_dir,
        max_smiles_length=args.max_smiles_length,
        max_heavy_atoms=args.max_heavy_atoms,
        label_min=args.label_min,
        label_max=args.label_max,
    )
    pipeline = summary["pipeline"]
    duplicates = summary["duplicates"]
    print(
        "Preprocessing complete: "
        f"{pipeline['input_rows']} input rows, "
        f"{pipeline['kept_rows']} kept, "
        f"{pipeline['removed_rows']} removed."
    )
    print(
        f"Canonical conflicts: {duplicates['canonical_conflict_groups']} groups; "
        f"exact duplicate input rows: {duplicates['exact_duplicate_rows']}."
    )
    print(f"Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
