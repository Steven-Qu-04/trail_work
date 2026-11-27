"""Independent checks for phase-three baseline results."""

from __future__ import annotations

import argparse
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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import build_feature_matrices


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


def _predict_from_artifact(
    artifact: dict[str, Any],
    smiles: list[str],
) -> np.ndarray:
    matrices = build_feature_matrices(smiles)
    if artifact["feature_set"] == "morgan":
        features = matrices["morgan"]
    elif artifact["feature_set"] == "combined":
        descriptors = matrices["descriptors"]
        imputer = artifact["descriptor_imputer"]
        scaler = artifact["descriptor_scaler"]
        if imputer is None:
            raise ValueError("Combined model artifact has no descriptor imputer.")
        descriptors = imputer.transform(descriptors)
        if scaler is not None:
            descriptors = scaler.transform(descriptors)
        features = np.hstack([matrices["morgan"], descriptors])
    else:
        raise ValueError(f"Unknown feature set: {artifact['feature_set']}")
    return np.asarray(artifact["model"].predict(features), dtype=float)


def run_audit(
    phase2_dir: Path,
    phase3_dir: Path,
    model_path: Path,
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

    train = pd.read_csv(phase2_dir / "train.csv")
    valid = pd.read_csv(phase2_dir / "valid.csv")
    predictions = pd.read_csv(phase3_dir / "valid_predictions.csv")
    comparison = pd.read_csv(phase3_dir / "model_comparison.csv")
    summary = json.loads(
        (phase3_dir / "model_selection.json").read_text(encoding="utf-8")
    )
    artifact = joblib.load(model_path)

    check(
        "P3_TRAIN_HASH",
        _sha256(phase2_dir / "train.csv") == summary["input"]["train_sha256"],
        "模型选择摘要记录的 train.csv 哈希与当前文件一致",
    )
    check(
        "P3_VALID_HASH",
        _sha256(phase2_dir / "valid.csv") == summary["input"]["valid_sha256"],
        "模型选择摘要记录的 valid.csv 哈希与当前文件一致",
    )
    check(
        "P3_TEST_NOT_USED",
        summary["input"]["test_used"] is False,
        "阶段三摘要明确记录测试集未使用",
    )
    check(
        "P3_TRAIN_VALID_DISJOINT",
        set(train["smiles"]).isdisjoint(set(valid["smiles"])),
        "训练集和验证集的 SMILES 交集为空",
    )
    check(
        "P3_PREDICTION_IDS",
        set(predictions["CMPD_CHEMBLID"]) == set(valid["CMPD_CHEMBLID"])
        and not predictions["CMPD_CHEMBLID"].duplicated().any(),
        "验证预测覆盖全部验证 ID 且每条仅一次",
    )
    merged = valid[["CMPD_CHEMBLID", "exp"]].merge(
        predictions[["CMPD_CHEMBLID", "y_true"]],
        on="CMPD_CHEMBLID",
        how="left",
        validate="one_to_one",
    )
    check(
        "P3_TRUE_LABELS",
        np.allclose(merged["exp"], merged["y_true"]),
        "预测文件中的真实标签与 valid.csv 完全一致",
    )

    recomputed_metrics = _metrics(
        predictions["y_true"].to_numpy(dtype=float),
        predictions["y_pred"].to_numpy(dtype=float),
    )
    saved_metrics = summary["best_candidate"]["valid_metrics"]
    metric_differences = {
        key: abs(float(recomputed_metrics[key]) - float(saved_metrics[key]))
        for key in recomputed_metrics
    }
    check(
        "P3_METRICS_RECOMPUTED",
        max(metric_differences.values()) < 1e-10,
        f"max_metric_difference={max(metric_differences.values()):.3e}",
    )

    best_row = comparison.sort_values("valid_rmse").iloc[0]
    check(
        "P3_BEST_CANDIDATE",
        best_row["name"] == summary["best_candidate"]["name"],
        f"best={best_row['name']}",
    )
    check(
        "P3_MODEL_ARTIFACT_METADATA",
        artifact["candidate_name"] == summary["best_candidate"]["name"]
        and artifact["trained_on"] == "train.csv only"
        and int(artifact["train_rows"]) == len(train),
        f"artifact={artifact['candidate_name']}, trained_on={artifact['trained_on']}",
    )

    artifact_predictions = _predict_from_artifact(
        artifact,
        valid["smiles"].tolist(),
    )
    saved_predictions_by_id = predictions.set_index("CMPD_CHEMBLID").loc[
        valid["CMPD_CHEMBLID"], "y_pred"
    ].to_numpy(dtype=float)
    check(
        "P3_ARTIFACT_PREDICTIONS",
        np.allclose(artifact_predictions, saved_predictions_by_id, rtol=0, atol=1e-12),
        f"max_prediction_difference="
        f"{np.max(np.abs(artifact_predictions - saved_predictions_by_id)):.3e}",
    )

    mean_row = comparison.loc[comparison["name"] == "mean_predictor"].iloc[0]
    check(
        "P3_BEATS_MEAN_BASELINE",
        best_row["valid_rmse"] < mean_row["valid_rmse"],
        f"best_rmse={best_row['valid_rmse']:.4f}, "
        f"mean_rmse={mean_row['valid_rmse']:.4f}",
    )
    check(
        "P3_VALIDATION_ONLY_SELECTION",
        all(
            not str(value).endswith("test.csv")
            for value in summary["input"].values()
            if isinstance(value, str)
        ),
        "阶段三输入摘要中没有测试集路径",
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
    (output_dir / "phase3_audit.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# 阶段三独立核查报告",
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
    (output_dir / "phase3_audit.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase2-dir",
        type=Path,
        default=root / "outputs" / "phase2",
    )
    parser.add_argument(
        "--phase3-dir",
        type=Path,
        default=root / "outputs" / "phase3",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=root / "models" / "phase3_best.joblib",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "outputs" / "qa",
    )
    args = parser.parse_args()
    results = run_audit(
        args.phase2_dir.resolve(),
        args.phase3_dir.resolve(),
        args.model.resolve(),
    )
    _write_report(args.output_dir.resolve(), results)
    failed = [result for result in results if not result["passed"]]
    print(f"Phase-three audit: {len(results) - len(failed)}/{len(results)} passed.")
    if failed:
        for result in failed:
            print(f"FAILED {result['check_id']}: {result['detail']}")
        raise SystemExit(1)
    print(f"Report: {args.output_dir.resolve() / 'phase3_audit.md'}")


if __name__ == "__main__":
    main()
