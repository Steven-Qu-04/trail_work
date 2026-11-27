"""Create final result manifests without retraining or re-evaluating test data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_summary_markdown(
    path: Path,
    summary: dict[str, Any],
) -> None:
    metrics = summary["final_metrics"]
    lines = [
        "# Lipophilicity 项目最终结果摘要",
        "",
        "本文件由 `src/finalize.py` 根据已有结果生成，不重新训练模型，"
        "也不重新评估测试集。",
        "",
        "## 数据",
        "",
        f"- 原始数据：{summary['data']['raw_rows']} 行；",
        f"- 清洗后：{summary['data']['cleaned_rows']} 行；",
        f"- 训练集：{summary['data']['train_rows']} 行；",
        f"- 验证集：{summary['data']['valid_rows']} 行；",
        f"- 测试集：{summary['data']['test_rows']} 行。",
        "",
        "## 最终模型",
        "",
        f"- 模型名称：`{summary['selected_model']['candidate_name']}`；",
        f"- 模型系列：`{summary['selected_model']['family']}`；",
        f"- 特征视角：`{summary['selected_model']['feature_view']}`；",
        f"- 合并特征维度：{summary['selected_model']['hybrid_feature_count']}；",
        f"- 模型 SHA256：`{summary['selected_model']['sha256']}`。",
        "",
        "## 指标",
        "",
        "| 数据集 | RMSE | MAE | R² |",
        "|---|---:|---:|---:|",
        f"| 验证集 | {summary['validation_metrics']['rmse']:.6f} | "
        f"{summary['validation_metrics']['mae']:.6f} | "
        f"{summary['validation_metrics']['r2']:.6f} |",
        f"| 测试集 | {metrics['rmse']:.6f} | {metrics['mae']:.6f} | "
        f"{metrics['r2']:.6f} |",
        "",
        "## 对照",
        "",
        f"- 阶段三 baseline 验证 RMSE："
        f"{summary['baseline_validation_metrics']['rmse']:.6f}；",
        f"- 阶段四改进模型验证 RMSE："
        f"{summary['validation_metrics']['rmse']:.6f}；",
        f"- 相对 baseline 降低："
        f"{summary['improvement']['validation_rmse_reduction']:.2%}；",
        "",
        "## 数据与评估纪律",
        "",
        "- 测试集在阶段三、四中未读取；",
        "- 最终测试评估只进行一次；",
        "- 测试结果没有用于回头调参；",
        "- 原始数据、清洗数据和测试集哈希均已记录；",
        "- 模型由训练集拟合，未使用验证或测试标签更新参数。",
        "",
        "## 主要证据",
        "",
        "- `outputs/phase5/test_report.md`",
        "- `outputs/qa/phase5_audit.md`",
        "- `models/model_manifest.json`",
        "- `outputs/final/file_hashes.json`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_quality_markdown(
    path: Path,
    quality: dict[str, Any],
) -> None:
    lines = [
        "# 最终质量检查报告",
        "",
        f"- 自动质量检查通过：{quality['all_passed']}",
        "",
        "## 阶段核查",
        "",
        "| 核查 | 通过 | 总数 | 结果 |",
        "|---|---:|---:|---|",
    ]
    for audit in quality["qa_audits"]:
        lines.append(
            f"| {audit['name']} | {audit['passed']} | "
            f"{audit['checks']} | "
            f"{'通过' if audit['all_passed'] else '失败'} |"
        )
    lines.extend(
        [
            "",
            "## 最终文件检查",
            "",
        ]
    )
    for key, value in quality["checks"].items():
        lines.append(f"- `{key}`：{value}")
    lines.extend(
        [
            "",
            "## 环境说明",
            "",
            "- `env.yml` 已通过 YAML 解析；",
            "- `env.yml` 已通过 Conda 离线依赖求解 dry-run；",
            "- 当前模型、测试报告和预测结果均来自已激活的 `trail_work` 环境；",
            "- 尚未执行一次全新环境下载安装后再复跑全部实验的验证。",
            "",
            "## 尚待阶段七完成",
            "",
        ]
    )
    for item in quality["pending_deliverables"]:
        lines.append(f"- {item}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def finalize(project_root: Path) -> dict[str, Any]:
    phase1_dir = project_root / "outputs" / "phase1"
    phase2_dir = project_root / "outputs" / "phase2"
    phase3_dir = project_root / "outputs" / "phase3"
    phase4_dir = project_root / "outputs" / "phase4"
    phase5_dir = project_root / "outputs" / "phase5"
    final_dir = project_root / "outputs" / "final"
    model_path = project_root / "models" / "phase4_best.joblib"

    required_files = [
        project_root / "Lipophilicity.csv",
        phase1_dir / "cleaned.csv",
        phase2_dir / "train.csv",
        phase2_dir / "valid.csv",
        phase2_dir / "test.csv",
        phase3_dir / "model_selection.json",
        phase4_dir / "model_selection.json",
        phase5_dir / "test_predictions.csv",
        phase5_dir / "test_report.json",
        model_path,
        project_root / "env.yml",
    ]
    missing = [str(path.relative_to(project_root)) for path in required_files if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required final files: {missing}")

    phase1 = _read_json(phase1_dir / "data_audit.json")
    phase2 = _read_json(phase2_dir / "data_split.json")
    phase3 = _read_json(phase3_dir / "model_selection.json")
    phase4 = _read_json(phase4_dir / "model_selection.json")
    phase5 = _read_json(phase5_dir / "test_report.json")
    artifact = joblib.load(model_path)

    if artifact["candidate_name"] != phase4["selected_model"]["name"]:
        raise ValueError("Saved model does not match phase-four selection.")
    if phase5["model"]["sha256"] != _sha256(model_path):
        raise ValueError("External-test report refers to a different model hash.")
    if phase5["input"]["sha256"] != _sha256(phase2_dir / "test.csv"):
        raise ValueError("External-test report refers to a different test file.")
    if phase3["input"]["test_used"] is not False or phase4["input"]["test_used"] is not False:
        raise ValueError("Model-selection artifacts do not preserve the test policy.")

    validation_metrics = phase4["selected_model"]["valid_metrics"]
    baseline_metrics = phase3["best_candidate"]["valid_metrics"]
    summary = {
        "data": {
            "raw_rows": int(phase1["pipeline"]["input_rows"]),
            "cleaned_rows": int(phase1["pipeline"]["kept_rows"]),
            "train_rows": int(phase2["splits"]["train"]["rows"]),
            "valid_rows": int(phase2["splits"]["valid"]["rows"]),
            "test_rows": int(phase2["splits"]["test"]["rows"]),
        },
        "selected_model": {
            "candidate_name": artifact["candidate_name"],
            "family": artifact["family"],
            "feature_view": artifact["feature_view"],
            "hybrid_feature_count": int(artifact["features"]["hybrid_feature_count"]),
            "path": "models/phase4_best.joblib",
            "sha256": _sha256(model_path),
            "trained_on": artifact["trained_on"],
            "train_rows": int(artifact["train_rows"]),
        },
        "validation_metrics": validation_metrics,
        "baseline_validation_metrics": baseline_metrics,
        "test_metrics": phase5["metrics"],
        "improvement": {
            "validation_rmse_reduction": float(
                (
                    baseline_metrics["rmse"]
                    - validation_metrics["rmse"]
                )
                / baseline_metrics["rmse"]
            )
        },
        "evaluation_policy": {
            "test_used_in_phase3_or_4": False,
            "test_evaluated_after_model_freeze": True,
            "test_sha256": _sha256(phase2_dir / "test.csv"),
        },
    }
    # Keep a compatible alias used by the Markdown renderer.
    summary["final_metrics"] = summary["test_metrics"]
    _write_json(project_root / "models" / "model_manifest.json", summary)
    _write_json(final_dir / "summary.json", summary)
    _write_summary_markdown(final_dir / "summary.md", summary)

    hash_paths = [
        project_root / "Lipophilicity.csv",
        project_root / "env.yml",
        project_root / "README.md",
        phase1_dir / "cleaned.csv",
        phase2_dir / "train.csv",
        phase2_dir / "valid.csv",
        phase2_dir / "test.csv",
        phase4_dir / "model_comparison.csv",
        model_path,
        phase5_dir / "test_predictions.csv",
        phase5_dir / "test_report.json",
    ]
    hash_manifest = {
        str(path.relative_to(project_root)).replace("\\", "/"): {
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
        }
        for path in hash_paths
    }
    _write_json(final_dir / "file_hashes.json", hash_manifest)

    checks = {
        "required_files_present": True,
        "raw_rows": summary["data"]["raw_rows"],
        "cleaned_rows": summary["data"]["cleaned_rows"],
        "split_rows_match_cleaned": (
            summary["data"]["train_rows"]
            + summary["data"]["valid_rows"]
            + summary["data"]["test_rows"]
            == summary["data"]["cleaned_rows"]
        ),
        "model_hash_matches_test_report": True,
        "test_hash_matches_test_report": True,
        "test_untouched_during_model_selection": True,
        "model_trained_on_train_only": artifact["trained_on"] == "train.csv only",
    }
    qa_sources = [
        ("阶段一、二", project_root / "outputs" / "qa" / "phase1_phase2_audit.json"),
        ("阶段三", project_root / "outputs" / "qa" / "phase3_audit.json"),
        ("阶段四", project_root / "outputs" / "qa" / "phase4_audit.json"),
        ("阶段五", project_root / "outputs" / "qa" / "phase5_audit.json"),
    ]
    qa_audits = []
    for name, source in qa_sources:
        if not source.exists():
            raise FileNotFoundError(f"Missing QA report: {source}")
        audit_summary = _read_json(source)["summary"]
        qa_audits.append({"name": name, **audit_summary})

    checks["all_stage_audits_passed"] = all(
        audit["all_passed"] for audit in qa_audits
    )
    quality = {
        "checks": checks,
        "qa_audits": qa_audits,
        "all_passed": all(
            value
            for value in checks.values()
            if isinstance(value, bool)
        ),
        "pending_deliverables": [
            "Final README content",
            "User-authored authenticity statement",
            "Git commit",
            "Full clean-environment installation and experiment rerun",
        ],
    }
    _write_json(final_dir / "quality_report.json", quality)
    _write_quality_markdown(final_dir / "quality_report.md", quality)
    return {"summary": summary, "quality": quality}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args()
    result = finalize(args.project_root.resolve())
    summary = result["summary"]
    print(f"Final model: {summary['selected_model']['candidate_name']}")
    print(
        "Validation RMSE="
        f"{summary['validation_metrics']['rmse']:.6f}, "
        "Test RMSE="
        f"{summary['test_metrics']['rmse']:.6f}"
    )
    print(
        f"Final quality checks passed: {result['quality']['all_passed']}"
    )


if __name__ == "__main__":
    main()
