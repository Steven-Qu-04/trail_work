"""Independent consistency checks for phases one and two.

This script intentionally does not import ``src.preprocess`` or ``src.split``.
It reads the raw input and generated artifacts, then recomputes critical
invariants through a separate code path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

SPLITS = ("train", "valid", "test")
SPLIT_FILES = {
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


def _canonical(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def _group_key(smiles: str) -> tuple[str, str]:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    scaffold_molecule = MurckoScaffold.GetScaffoldForMol(molecule)
    scaffold = Chem.MolToSmiles(
        scaffold_molecule,
        canonical=True,
        isomericSmiles=False,
    )
    return scaffold, scaffold if scaffold else f"ACYCLIC:{smiles}"


class Audit:
    def __init__(self) -> None:
        self.results: list[dict[str, Any]] = []

    def check(self, check_id: str, condition: bool, detail: str) -> None:
        self.results.append(
            {
                "check_id": check_id,
                "passed": bool(condition),
                "detail": detail,
            }
        )

    def passed(self) -> bool:
        return all(result["passed"] for result in self.results)


def _write_report(output_dir: Path, results: list[dict[str, Any]]) -> None:
    passed = sum(result["passed"] for result in results)
    payload = {
        "summary": {
            "checks": len(results),
            "passed": passed,
            "failed": len(results) - passed,
            "all_passed": passed == len(results),
        },
        "checks": results,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "phase1_phase2_audit.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# 阶段一、二独立核查报告",
        "",
        "该报告由 `qa/verify_phases_1_2.py` 生成。脚本不导入阶段一、"
        "阶段二的主程序，独立读取原始数据、中间结果和最终输出。",
        "",
        f"- 检查总数：{len(results)}",
        f"- 通过：{passed}",
        f"- 失败：{len(results) - passed}",
        "",
        "| 检查项 | 结果 | 证据 |",
        "|---|---|---|",
    ]
    for result in results:
        status = "通过" if result["passed"] else "失败"
        detail = str(result["detail"]).replace("|", "\\|")
        lines.append(
            f"| `{result['check_id']}` | {status} | {detail} |"
        )
    (output_dir / "phase1_phase2_audit.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def run_audit(raw_path: Path, phase1_dir: Path, phase2_dir: Path) -> list[dict[str, Any]]:
    audit = Audit()

    raw = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    cleaned = pd.read_csv(phase1_dir / "cleaned.csv")
    audit_rows = pd.read_csv(phase1_dir / "record_audit.csv")
    excluded = pd.read_csv(phase1_dir / "excluded_records.csv")
    phase1_summary = json.loads(
        (phase1_dir / "data_audit.json").read_text(encoding="utf-8")
    )

    audit.check(
        "P1_RAW_SHA256",
        _sha256(raw_path) == phase1_summary["input"]["sha256"],
        "阶段一报告记录的原始数据哈希与当前文件一致",
    )
    audit.check(
        "P1_AUDIT_ROW_COUNT",
        len(raw) == len(audit_rows) == 4200,
        f"raw={len(raw)}, record_audit={len(audit_rows)}",
    )
    audit.check(
        "P1_AUDIT_SOURCE_ROWS",
        set(audit_rows["source_row"].astype(int))
        == set(range(2, len(raw) + 2)),
        "逐行审计覆盖 CSV 的每一个数据行且没有重复来源行",
    )
    audit.check(
        "P1_KEPT_COUNT_MATCHES_CLEAN",
        int(audit_rows["kept"].astype(bool).sum()) == len(cleaned),
        f"kept audit={int(audit_rows['kept'].astype(bool).sum())}, "
        f"cleaned={len(cleaned)}",
    )
    audit.check(
        "P1_REMOVED_COUNT_MATCHES_AUDIT",
        int((~audit_rows["kept"].astype(bool)).sum())
        == len(excluded)
        == 422,
        f"excluded audit={int((~audit_rows['kept'].astype(bool)).sum())}, "
        f"excluded file={len(excluded)}",
    )
    audit.check(
        "P1_KEPT_AND_EXCLUDED_DISJOINT",
        set(
            audit_rows.loc[
                audit_rows["kept"].astype(bool), "source_row"
            ].astype(int)
        ).isdisjoint(
            set(
                audit_rows.loc[
                    ~audit_rows["kept"].astype(bool), "source_row"
                ].astype(int)
            )
        ),
        "kept 与 excluded 的来源行互不重叠",
    )
    audit.check(
        "P1_CLEAN_SCHEMA",
        cleaned.columns.tolist() == ["CMPD_CHEMBLID", "exp", "smiles"],
        f"columns={cleaned.columns.tolist()}",
    )
    audit.check(
        "P1_CLEAN_NO_MISSING",
        not cleaned.isna().any().any(),
        f"missing={cleaned.isna().sum().to_dict()}",
    )
    audit.check(
        "P1_CLEAN_UNIQUE_IDS_AND_SMILES",
        not cleaned["CMPD_CHEMBLID"].duplicated().any()
        and not cleaned["smiles"].duplicated().any(),
        f"duplicate_ids={int(cleaned['CMPD_CHEMBLID'].duplicated().sum())}, "
        f"duplicate_smiles={int(cleaned['smiles'].duplicated().sum())}",
    )
    audit.check(
        "P1_CLEAN_LABELS_NUMERIC",
        pd.api.types.is_numeric_dtype(cleaned["exp"])
        and np.isfinite(cleaned["exp"].to_numpy()).all(),
        f"dtype={cleaned['exp'].dtype}",
    )
    audit.check(
        "P1_CLEAN_LABEL_RANGE",
        float(cleaned["exp"].min()) == -1.5
        and float(cleaned["exp"].max()) == 4.5,
        f"range=[{cleaned['exp'].min()}, {cleaned['exp'].max()}]",
    )

    canonical_values = [_canonical(value) for value in cleaned["smiles"]]
    audit.check(
        "P1_CLEAN_CANONICAL_SMILES",
        canonical_values == cleaned["smiles"].tolist(),
        "全部清洗后 SMILES 重新解析并规范化后与原值一致",
    )

    raw_numeric = pd.to_numeric(raw["exp"], errors="coerce")
    trace_failures: list[str] = []
    for row in cleaned.itertuples(index=False):
        candidates = raw.loc[
            raw["CMPD_CHEMBLID"].eq(row.CMPD_CHEMBLID)
        ].index
        if len(candidates) == 0:
            trace_failures.append(f"{row.CMPD_CHEMBLID}:missing_raw_id")
            continue
        label_matches = any(
            pd.notna(raw_numeric.loc[index])
            and np.isclose(float(raw_numeric.loc[index]), float(row.exp))
            for index in candidates
        )
        smiles_matches = any(
            _canonical(raw.loc[index, "smiles"]) == row.smiles
            for index in candidates
        )
        if not label_matches or not smiles_matches:
            trace_failures.append(f"{row.CMPD_CHEMBLID}:value_mismatch")
    audit.check(
        "P1_CLEAN_TRACES_TO_RAW",
        not trace_failures,
        f"trace_failures={trace_failures[:5]}, total={len(trace_failures)}",
    )

    exact_duplicate_rows = int(raw.duplicated().sum())
    audit.check(
        "P1_EXACT_DUPLICATE_COUNT",
        exact_duplicate_rows
        == phase1_summary["duplicates"]["exact_duplicate_rows"]
        == 410,
        f"recomputed={exact_duplicate_rows}",
    )
    audit.check(
        "P1_CONFLICT_REPORT",
        phase1_summary["duplicates"]["canonical_conflict_groups"] == 2
        and phase1_summary["duplicates"]["canonical_conflict_rows"] == 4,
        "阶段一报告记录 2 组、4 行标签冲突",
    )

    assignments = pd.read_csv(phase2_dir / "split_assignments.csv")
    phase2_summary = json.loads(
        (phase2_dir / "data_split.json").read_text(encoding="utf-8")
    )
    split_frames = {
        name: pd.read_csv(phase2_dir / SPLIT_FILES[name]) for name in SPLITS
    }
    split_counts = {
        name: len(frame) for name, frame in split_frames.items()
    }

    audit.check(
        "P2_CLEAN_SHA256",
        _sha256(phase1_dir / "cleaned.csv")
        == phase2_summary["input"]["sha256"],
        "阶段二报告记录的输入哈希与当前 cleaned.csv 一致",
    )
    audit.check(
        "P2_ASSIGNMENT_ROW_COUNT",
        len(assignments) == len(cleaned) == 3778,
        f"assignments={len(assignments)}, cleaned={len(cleaned)}",
    )
    audit.check(
        "P2_ASSIGNMENT_UNIQUE_IDS_AND_SMILES",
        not assignments["CMPD_CHEMBLID"].duplicated().any()
        and not assignments["smiles"].duplicated().any(),
        "split_assignments 中 ID 和 SMILES 均唯一",
    )

    clean_ids = set(cleaned["CMPD_CHEMBLID"])
    assignment_ids = set(assignments["CMPD_CHEMBLID"])
    split_id_sets = {
        name: set(frame["CMPD_CHEMBLID"]) for name, frame in split_frames.items()
    }
    audit.check(
        "P2_PARTITION_EXACT",
        assignment_ids == clean_ids
        and set().union(*split_id_sets.values()) == clean_ids,
        "三个子集的 ID 并集严格等于清洗数据 ID 集合",
    )
    pairwise_id_overlap = {
        f"{first}-{second}": len(
            split_id_sets[first] & split_id_sets[second]
        )
        for first, second in (
            ("train", "valid"),
            ("train", "test"),
            ("valid", "test"),
        )
    }
    audit.check(
        "P2_NO_ID_OVERLAP",
        not any(pairwise_id_overlap.values()),
        f"pairwise_id_overlap={pairwise_id_overlap}",
    )
    audit.check(
        "P2_SPLIT_COUNTS",
        split_counts == {"train": 2644, "valid": 567, "test": 567},
        f"counts={split_counts}",
    )

    subset_mismatches = 0
    for name, frame in split_frames.items():
        expected = assignments.loc[
            assignments["split"].eq(name), ["CMPD_CHEMBLID", "exp", "smiles"]
        ].sort_values("CMPD_CHEMBLID")
        actual = frame.sort_values("CMPD_CHEMBLID")
        if not expected.reset_index(drop=True).equals(actual.reset_index(drop=True)):
            subset_mismatches += 1
    audit.check(
        "P2_SUBSET_FILES_MATCH_ASSIGNMENTS",
        subset_mismatches == 0,
        f"mismatched_split_files={subset_mismatches}",
    )

    recomputed_scaffolds = [
        _group_key(smiles) for smiles in assignments["smiles"]
    ]
    recomputed_scaffold_values = [item[0] for item in recomputed_scaffolds]
    recomputed_keys = [item[1] for item in recomputed_scaffolds]
    audit.check(
        "P2_SCAFFOLDS_RECOMPUTED",
        recomputed_scaffold_values
        == assignments["murcko_scaffold"].fillna("").tolist()
        and recomputed_keys == assignments["scaffold_group_key"].tolist(),
        "独立重算的 Murcko 骨架和分组键与阶段二输出完全一致",
    )
    groups_per_split = {
        name: set(
            assignments.loc[
                assignments["split"].eq(name), "scaffold_group_key"
            ]
        )
        for name in SPLITS
    }
    pairwise_group_overlap = {
        f"{first}-{second}": len(
            groups_per_split[first] & groups_per_split[second]
        )
        for first, second in (
            ("train", "valid"),
            ("train", "test"),
            ("valid", "test"),
        )
    }
    audit.check(
        "P2_NO_SCAFFOLD_OVERLAP",
        not any(pairwise_group_overlap.values()),
        f"pairwise_scaffold_overlap={pairwise_group_overlap}",
    )
    group_split_counts = assignments.groupby("scaffold_group_key")["split"].nunique()
    audit.check(
        "P2_GROUPS_NOT_SPLIT",
        bool((group_split_counts == 1).all()),
        f"groups_crossing_splits={int((group_split_counts != 1).sum())}",
    )

    labels_by_id = cleaned.set_index("CMPD_CHEMBLID")["exp"]
    label_mismatches = 0
    for frame in split_frames.values():
        for row in frame.itertuples(index=False):
            if not np.isclose(float(row.exp), float(labels_by_id.loc[row.CMPD_CHEMBLID])):
                label_mismatches += 1
    audit.check(
        "P2_LABELS_MATCH_CLEAN",
        label_mismatches == 0,
        f"label_mismatches={label_mismatches}",
    )
    return audit.results


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        type=Path,
        default=project_root / "Lipophilicity.csv",
    )
    parser.add_argument(
        "--phase1-dir",
        type=Path,
        default=project_root / "outputs" / "phase1",
    )
    parser.add_argument(
        "--phase2-dir",
        type=Path,
        default=project_root / "outputs" / "phase2",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "outputs" / "qa",
    )
    args = parser.parse_args()

    results = run_audit(
        args.raw.resolve(),
        args.phase1_dir.resolve(),
        args.phase2_dir.resolve(),
    )
    _write_report(args.output_dir.resolve(), results)
    failed = [result for result in results if not result["passed"]]
    print(f"Independent audit: {len(results) - len(failed)}/{len(results)} passed.")
    if failed:
        for result in failed:
            print(f"FAILED {result['check_id']}: {result['detail']}")
        raise SystemExit(1)
    print(f"Report: {(args.output_dir.resolve() / 'phase1_phase2_audit.md')}")


if __name__ == "__main__":
    main()
