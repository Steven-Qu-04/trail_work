"""Independent checks for the stage-four improved model."""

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
from src.graph_features import wl_graph_fingerprints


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


def _predict(
    artifact: dict[str, Any],
    smiles: list[str],
) -> np.ndarray:
    base = build_feature_matrices(smiles)
    descriptors = artifact["descriptor_imputer"].transform(base["descriptors"])
    view = artifact["feature_view"]
    graph = wl_graph_fingerprints(smiles)
    if view == "wl_desc":
        features = np.hstack([graph, descriptors])
    elif view == "morgan_wl_desc":
        features = np.hstack([base["morgan"], graph, descriptors])
    else:
        raise ValueError(f"Unknown phase-four feature view: {view}")
    return np.asarray(artifact["model"].predict(features), dtype=float)


def run_audit(
    phase2_dir: Path,
    phase3_dir: Path,
    phase4_dir: Path,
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
    predictions = pd.read_csv(phase4_dir / "valid_predictions.csv")
    comparison = pd.read_csv(phase4_dir / "model_comparison.csv")
    summary = json.loads(
        (phase4_dir / "model_selection.json").read_text(encoding="utf-8")
    )
    phase3_summary = json.loads(
        (phase3_dir / "model_selection.json").read_text(encoding="utf-8")
    )
    artifact = joblib.load(model_path)

    check(
        "P4_TRAIN_HASH",
        _sha256(phase2_dir / "train.csv") == summary["input"]["train_sha256"],
        "阶段四报告的 train.csv 哈希与当前文件一致",
    )
    check(
        "P4_VALID_HASH",
        _sha256(phase2_dir / "valid.csv") == summary["input"]["valid_sha256"],
        "阶段四报告的 valid.csv 哈希与当前文件一致",
    )
    check(
        "P4_TEST_NOT_USED",
        summary["input"]["test_used"] is False,
        "阶段四摘要明确记录测试集未使用",
    )
    check(
        "P4_TRAIN_VALID_DISJOINT",
        set(train["smiles"]).isdisjoint(set(valid["smiles"])),
        "训练集与验证集的 SMILES 交集为空",
    )
    check(
        "P4_PREDICTION_IDS",
        set(predictions["CMPD_CHEMBLID"]) == set(valid["CMPD_CHEMBLID"])
        and not predictions["CMPD_CHEMBLID"].duplicated().any(),
        "验证预测覆盖全部验证 ID 且每条一次",
    )
    merged = valid[["CMPD_CHEMBLID", "exp"]].merge(
        predictions[["CMPD_CHEMBLID", "y_true"]],
        on="CMPD_CHEMBLID",
        validate="one_to_one",
    )
    check(
        "P4_TRUE_LABELS",
        np.allclose(merged["exp"], merged["y_true"]),
        "预测文件中的真实标签与 valid.csv 一致",
    )

    recomputed = _metrics(
        predictions["y_true"].to_numpy(dtype=float),
        predictions["y_pred"].to_numpy(dtype=float),
    )
    saved = summary["selected_model"]["valid_metrics"]
    max_metric_difference = max(
        abs(float(recomputed[key]) - float(saved[key]))
        for key in recomputed
    )
    check(
        "P4_METRICS_RECOMPUTED",
        max_metric_difference < 1e-10,
        f"max_metric_difference={max_metric_difference:.3e}",
    )

    best_candidate = comparison.sort_values("valid_rmse").iloc[0]
    check(
        "P4_BEST_CANDIDATE",
        best_candidate["name"] == summary["selected_model"]["name"],
        f"best_candidate={best_candidate['name']}",
    )
    baseline_rmse = float(phase3_summary["best_candidate"]["valid_metrics"]["rmse"])
    selected_rmse = float(summary["selected_model"]["valid_metrics"]["rmse"])
    check(
        "P4_IMPROVES_BASELINE",
        selected_rmse < baseline_rmse,
        f"phase4={selected_rmse:.6f}, phase3={baseline_rmse:.6f}",
    )
    check(
        "P4_ARTIFACT_METADATA",
        artifact["candidate_name"] == summary["selected_model"]["name"]
        and artifact["trained_on"] == "train.csv only"
        and int(artifact["train_rows"]) == len(train),
        f"artifact={artifact['candidate_name']}, trained_on={artifact['trained_on']}",
    )

    artifact_predictions = _predict(artifact, valid["smiles"].tolist())
    saved_by_id = predictions.set_index("CMPD_CHEMBLID").loc[
        valid["CMPD_CHEMBLID"], "y_pred"
    ].to_numpy(dtype=float)
    max_prediction_difference = float(
        np.max(np.abs(artifact_predictions - saved_by_id))
    )
    check(
        "P4_ARTIFACT_PREDICTIONS",
        max_prediction_difference < 1e-12,
        f"max_prediction_difference={max_prediction_difference:.3e}",
    )
    check(
        "P4_LITERATURE_METADATA",
        {"molecule_net", "wl_graph_kernel", "dmpnn"}
        == set(summary["literature"]),
        "报告包含 MoleculeNet、WL 图核和 D-MPNN 的启发说明",
    )
    check(
        "P4_NO_DMPNN_OVERCLAIM",
        summary["literature"]["dmpnn"]["idea_used"]
        .lower()
        .find("not reproduced")
        >= 0,
        "报告明确说明没有复现完整 D-MPNN",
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
    (output_dir / "phase4_audit.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# 阶段四独立核查报告",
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
    (output_dir / "phase4_audit.md").write_text(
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
        "--phase4-dir",
        type=Path,
        default=root / "outputs" / "phase4",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=root / "models" / "phase4_best.joblib",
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
        args.phase4_dir.resolve(),
        args.model.resolve(),
    )
    _write_report(args.output_dir.resolve(), results)
    failed = [result for result in results if not result["passed"]]
    print(f"Phase-four audit: {len(results) - len(failed)}/{len(results)} passed.")
    if failed:
        for result in failed:
            print(f"FAILED {result['check_id']}: {result['detail']}")
        raise SystemExit(1)
    print(f"Report: {args.output_dir.resolve() / 'phase4_audit.md'}")


if __name__ == "__main__":
    main()
