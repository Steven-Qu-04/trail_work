"""Independent checks for the frozen external-test inference interface."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    residuals = y_true - y_pred
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson": float(np.corrcoef(y_true, y_pred)[0, 1]),
        "spearman": float(spearmanr(y_true, y_pred).statistic),
        "max_abs_error": float(np.max(np.abs(residuals))),
        "residual_mean": float(np.mean(residuals)),
        "residual_std": float(np.std(residuals, ddof=1)),
    }


def run_audit(
    phase2_dir: Path,
    phase3_dir: Path,
    phase4_dir: Path,
    phase5_dir: Path,
    model_path: Path,
    prediction_source_path: Path,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    def check(check_id: str, condition: bool, detail: str) -> None:
        results.append(
            {
                "check_id": check_id,
                "passed": bool(condition),
                "detail": detail,
            }
        )

    test_input = pd.read_csv(phase2_dir / "test.csv")
    test_predictions = pd.read_csv(phase5_dir / "test_predictions.csv")
    test_report = json.loads(
        (phase5_dir / "test_report.json").read_text(encoding="utf-8")
    )
    valid_predictions = pd.read_csv(phase5_dir / "valid_smoke_predictions.csv")
    phase4_predictions = pd.read_csv(phase4_dir / "valid_predictions.csv")
    phase3_summary = json.loads(
        (phase3_dir / "model_selection.json").read_text(encoding="utf-8")
    )
    phase4_summary = json.loads(
        (phase4_dir / "model_selection.json").read_text(encoding="utf-8")
    )
    artifact = joblib.load(model_path)

    check(
        "P5_TEST_HASH",
        _sha256(phase2_dir / "test.csv") == test_report["input"]["sha256"],
        "测试报告记录的 test.csv 哈希与当前文件一致",
    )
    check(
        "P5_MODEL_HASH",
        _sha256(model_path) == test_report["model"]["sha256"],
        "测试报告记录的模型哈希与当前模型一致",
    )
    check(
        "P5_MODEL_METADATA",
        artifact["candidate_name"]
        == test_report["model"]["candidate_name"]
        == "hgb_hybrid_default"
        and artifact["trained_on"] == "train.csv only"
        and int(artifact["train_rows"]) == 2644,
        f"candidate={artifact['candidate_name']}, trained_on={artifact['trained_on']}",
    )
    check(
        "P5_TEST_WAS_SEALED_IN_SELECTION",
        phase3_summary["input"]["test_used"] is False
        and phase4_summary["input"]["test_used"] is False,
        "阶段三和阶段四均记录测试集未使用",
    )
    check(
        "P5_ROW_COUNT",
        len(test_input) == len(test_predictions) == 567,
        f"input={len(test_input)}, predictions={len(test_predictions)}",
    )
    check(
        "P5_STATUS_ALL_OK",
        bool(test_predictions["status"].eq("ok").all()),
        f"status_counts={test_predictions['status'].value_counts().to_dict()}",
    )
    check(
        "P5_IDS_AND_LABELS",
        set(test_input["CMPD_CHEMBLID"]) == set(test_predictions["CMPD_CHEMBLID"])
        and not test_predictions["CMPD_CHEMBLID"].duplicated().any()
        and np.allclose(
            test_predictions.set_index("CMPD_CHEMBLID")
            .loc[test_input["CMPD_CHEMBLID"], "exp"]
            .to_numpy(),
            test_input["exp"].to_numpy(),
        ),
        "输出 ID 覆盖完整且真实标签与测试输入一致",
    )
    recomputed = _metrics(
        test_predictions["exp"].to_numpy(dtype=float),
        test_predictions["predicted_logD"].to_numpy(dtype=float),
    )
    max_metric_difference = max(
        abs(float(recomputed[key]) - float(test_report["metrics"][key]))
        for key in recomputed
    )
    check(
        "P5_METRICS_RECOMPUTED",
        max_metric_difference < 1e-10,
        f"max_metric_difference={max_metric_difference:.3e}",
    )
    residual_difference = float(
        np.max(
            np.abs(
                test_predictions["residual"]
                - (
                    test_predictions["exp"]
                    - test_predictions["predicted_logD"]
                )
            )
        )
    )
    check(
        "P5_RESIDUALS",
        residual_difference < 1e-12,
        f"max_residual_difference={residual_difference:.3e}",
    )
    check(
        "P5_VALID_SMOKE_IDS",
        set(valid_predictions["CMPD_CHEMBLID"])
        == set(phase4_predictions["CMPD_CHEMBLID"]),
        "验证集 smoke 预测 ID 与阶段四验证预测一致",
    )
    valid_smoke_diff = float(
        np.max(
            np.abs(
                valid_predictions.set_index("CMPD_CHEMBLID")
                .loc[phase4_predictions["CMPD_CHEMBLID"], "predicted_logD"]
                .to_numpy()
                - phase4_predictions.set_index("CMPD_CHEMBLID")
                .loc[phase4_predictions["CMPD_CHEMBLID"], "y_pred"]
                .to_numpy()
            )
        )
    )
    check(
        "P5_VALID_SMOKE_REPRODUCES_PHASE4",
        valid_smoke_diff < 1e-12,
        f"max_prediction_difference={valid_smoke_diff:.3e}",
    )

    source_text = prediction_source_path.read_text(encoding="utf-8")
    tree = ast.parse(source_text)
    function_defs = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    fit_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "fit"
    ]
    feature_function = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and node.name == "_prediction_features"
        ),
        None,
    )
    feature_arguments = (
        [argument.arg for argument in feature_function.args.args]
        if feature_function is not None
        else []
    )
    check(
        "P5_INFERENCE_HAS_NO_TRAINING",
        not fit_calls and "run_prediction" in function_defs,
        f"fit_calls={len(fit_calls)}",
    )
    check(
        "P5_FEATURES_DO_NOT_ACCEPT_TARGET",
        feature_arguments == ["artifact", "smiles"],
        f"feature_function_arguments={feature_arguments}",
    )
    return results


def _write_report(output_dir: Path, results: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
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
    (output_dir / "phase5_audit.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# 阶段五独立核查报告",
        "",
        f"- 检查总数：{len(results)}",
        f"- 通过：{passed}",
        f"- 失败：{len(results) - passed}",
        "",
        "| 检查项 | 结果 | 证据 |",
        "|---|---|---|",
    ]
    for result in results:
        lines.append(
            f"| `{result['check_id']}` | "
            f"{'通过' if result['passed'] else '失败'} | {result['detail']} |"
        )
    (output_dir / "phase5_audit.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase2-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "phase2",
    )
    parser.add_argument(
        "--phase3-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "phase3",
    )
    parser.add_argument(
        "--phase4-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "phase4",
    )
    parser.add_argument(
        "--phase5-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "phase5",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "models" / "phase4_best.joblib",
    )
    parser.add_argument(
        "--prediction-source",
        type=Path,
        default=PROJECT_ROOT / "src" / "predict.py",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "qa",
    )
    args = parser.parse_args()
    results = run_audit(
        args.phase2_dir.resolve(),
        args.phase3_dir.resolve(),
        args.phase4_dir.resolve(),
        args.phase5_dir.resolve(),
        args.model.resolve(),
        args.prediction_source.resolve(),
    )
    _write_report(args.output_dir.resolve(), results)
    failed = [result for result in results if not result["passed"]]
    print(f"Phase-five audit: {len(results) - len(failed)}/{len(results)} passed.")
    if failed:
        for result in failed:
            print(f"FAILED {result['check_id']}: {result['detail']}")
        raise SystemExit(1)
    print(f"Report: {args.output_dir.resolve() / 'phase5_audit.md'}")


if __name__ == "__main__":
    main()
