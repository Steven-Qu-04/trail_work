"""Run a frozen Lipophilicity model on an external CSV and report metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (
    DESCRIPTOR_NAMES,
    MORGAN_BITS,
    MORGAN_RADIUS,
    build_feature_matrices,
)
from src.graph_features import WL_BITS, WL_RADIUS, wl_graph_fingerprints
from src.train import regression_metrics

RDLogger.DisableLog("rdApp.*")

REQUIRED_COLUMNS = ("CMPD_CHEMBLID", "exp", "smiles")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_smiles(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("RDKit could not parse SMILES")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def _prediction_features(
    artifact: dict[str, Any],
    smiles: list[str],
) -> np.ndarray:
    base = build_feature_matrices(smiles)
    descriptor_imputer = artifact.get("descriptor_imputer")
    if descriptor_imputer is None:
        raise ValueError("Model artifact is missing the descriptor imputer.")
    descriptors = descriptor_imputer.transform(base["descriptors"])

    if artifact.get("feature_view") == "morgan_wl_desc":
        feature_config = artifact["features"]
        graph = wl_graph_fingerprints(
            smiles,
            radius=int(feature_config["wl_radius"]),
            n_bits=int(feature_config["wl_bits"]),
        )
        features = np.hstack([base["morgan"], graph, descriptors])
    elif artifact.get("feature_view") == "wl_desc":
        feature_config = artifact["features"]
        graph = wl_graph_fingerprints(
            smiles,
            radius=int(feature_config["wl_radius"]),
            n_bits=int(feature_config["wl_bits"]),
        )
        features = np.hstack([graph, descriptors])
    elif artifact.get("feature_set") == "morgan":
        features = base["morgan"]
    elif artifact.get("feature_set") == "combined":
        scaler = artifact.get("descriptor_scaler")
        if scaler is not None:
            descriptors = scaler.transform(descriptors)
        features = np.hstack([base["morgan"], descriptors])
    else:
        raise ValueError("Unsupported model artifact feature configuration.")

    return np.asarray(features, dtype=np.float64)


def _validate_artifact(artifact: dict[str, Any]) -> None:
    if artifact.get("trained_on") != "train.csv only":
        raise ValueError("Model artifact does not record train-only fitting.")
    feature_config = artifact.get("features", artifact.get("feature_manifest"))
    if not isinstance(feature_config, dict):
        raise ValueError("Model artifact has no feature manifest.")
    if (
        int(feature_config["morgan_radius"]) != MORGAN_RADIUS
        or int(feature_config["morgan_bits"]) != MORGAN_BITS
        or tuple(feature_config["descriptor_names"]) != DESCRIPTOR_NAMES
    ):
        raise ValueError("Current feature code does not match the model artifact.")
    if artifact.get("feature_view") in {"morgan_wl_desc", "wl_desc"}:
        if (
            int(feature_config["wl_radius"]) != WL_RADIUS
            or int(feature_config["wl_bits"]) != WL_BITS
        ):
            raise ValueError("Current WL feature code does not match the model artifact.")


def _residual_quantiles(predictions: pd.DataFrame) -> dict[str, float | None]:
    residuals = predictions.loc[
        predictions["residual"].notna(), "residual"
    ]
    if residuals.empty:
        return {
            "q05": None,
            "q25": None,
            "median": None,
            "q75": None,
            "q95": None,
        }
    quantiles = residuals.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "q05": float(quantiles.loc[0.05]),
        "q25": float(quantiles.loc[0.25]),
        "median": float(quantiles.loc[0.5]),
        "q75": float(quantiles.loc[0.75]),
        "q95": float(quantiles.loc[0.95]),
    }


def _write_markdown_report(
    path: Path,
    summary: dict[str, Any],
) -> None:
    metrics = summary["metrics"]

    def metric_text(name: str) -> str:
        value = metrics[name] if metrics is not None else None
        return "不可计算" if value is None else f"{value:.6f}"

    lines = [
        "# 外部测试集检验报告",
        "",
        f"- 输入文件：`{summary['input']['path']}`",
        f"- 输入行数：{summary['input']['rows']}",
        f"- 成功预测：{summary['prediction_counts']['predicted']}",
        f"- 非法 SMILES：{summary['prediction_counts']['invalid_smiles']}",
        f"- 可计算监督指标的行数："
        f"{summary['prediction_counts']['labeled_and_predicted']}",
        f"- 模型：`{summary['model']['candidate_name']}`",
        f"- 模型 SHA256：`{summary['model']['sha256']}`",
        "",
        "## 指标",
        "",
    ]
    if metrics is None:
        lines.append("输入没有足够的有效真实标签，无法计算监督指标。")
    else:
        lines.extend(
            [
                "| 指标 | 数值 |",
                "|---|---:|",
                f"| RMSE | {metric_text('rmse')} |",
                f"| MAE | {metric_text('mae')} |",
                f"| R² | {metric_text('r2')} |",
                f"| Pearson | {metric_text('pearson')} |",
                f"| Spearman | {metric_text('spearman')} |",
                f"| 最大绝对误差 | {metric_text('max_abs_error')} |",
            ]
        )
    lines.extend(
        [
            "",
            "## 残差统计",
            "",
        ]
    )
    for key, value in summary["residual_quantiles"].items():
        lines.append(f"- `{key}`：{value}")

    lines.extend(
        [
            "",
            "## 说明",
            "",
            "- 真实标签只用于预测完成后的报告计算，不参与模型输入；",
            "- 非法 SMILES 不会被静默填充，输出中会保留行状态和错误原因；",
            "- 本报告由独立 `predict.py` 接口生成，推理过程不会重新训练模型；",
            "- 外部测试结果不得用于回头调参，否则测试集将失去独立性。",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_prediction(
    input_path: Path,
    model_path: Path,
    output_path: Path,
    report_path: Path,
    report_markdown_path: Path,
) -> dict[str, Any]:
    input_path = input_path.resolve()
    model_path = model_path.resolve()
    output_path = output_path.resolve()
    report_path = report_path.resolve()
    report_markdown_path = report_markdown_path.resolve()

    data = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(f"Input is missing required columns: {missing_columns}")

    unexpected_columns = [
        column for column in data.columns if column not in REQUIRED_COLUMNS
    ]
    artifact = joblib.load(model_path)
    _validate_artifact(artifact)

    statuses: list[str] = []
    errors: list[str] = []
    canonical_smiles: list[str] = []
    labels: list[float | None] = []
    valid_indices: list[int] = []

    for index, row in data.iterrows():
        smiles = row["smiles"].strip()
        exp_text = row["exp"].strip()
        status = "ok"
        error = ""

        label: float | None = None
        if exp_text != "":
            try:
                candidate = float(exp_text)
            except ValueError:
                status = "label_invalid"
                error = "exp is not numeric"
            else:
                if math.isfinite(candidate):
                    label = candidate
                else:
                    status = "label_invalid"
                    error = "exp is not finite"
        else:
            status = "label_missing"
            error = "exp is blank"
        labels.append(label)

        try:
            if smiles == "":
                raise ValueError("SMILES is blank")
            canonical = _canonical_smiles(smiles)
        except Exception as exception:
            status = "invalid_smiles"
            error = str(exception)
            canonical_smiles.append("")
        else:
            canonical_smiles.append(canonical)
            valid_indices.append(index)
        statuses.append(status)
        errors.append(error)

    predictions = np.full(len(data), np.nan, dtype=float)
    if valid_indices:
        valid_smiles = [canonical_smiles[index] for index in valid_indices]
        features = _prediction_features(artifact, valid_smiles)
        valid_predictions = np.asarray(
            artifact["model"].predict(features),
            dtype=float,
        )
        predictions[valid_indices] = valid_predictions

    output = pd.DataFrame(
        {
            "CMPD_CHEMBLID": data["CMPD_CHEMBLID"].tolist(),
            "exp": [
                None if value is None else float(value)
                for value in labels
            ],
            "smiles": data["smiles"].tolist(),
            "canonical_smiles": canonical_smiles,
            "predicted_logD": predictions,
            "status": statuses,
            "error": errors,
        }
    )
    output["residual"] = output["exp"] - output["predicted_logD"]
    output["abs_error"] = output["residual"].abs()

    metric_mask = (
        output["exp"].notna()
        & output["predicted_logD"].notna()
    )
    if metric_mask.any():
        metrics = regression_metrics(
            output.loc[metric_mask, "exp"].to_numpy(dtype=float),
            output.loc[metric_mask, "predicted_logD"].to_numpy(dtype=float),
        )
    else:
        metrics = None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_markdown_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False, encoding="utf-8")
    largest_errors_path = output_path.with_name(
        f"{output_path.stem}_largest_errors.csv"
    )
    output.sort_values(
        "abs_error", ascending=False, na_position="last"
    ).head(20).to_csv(largest_errors_path, index=False, encoding="utf-8")

    summary: dict[str, Any] = {
        "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "input": {
            "path": str(input_path),
            "sha256": _sha256(input_path),
            "rows": int(len(data)),
            "columns": data.columns.tolist(),
            "unexpected_columns": unexpected_columns,
        },
        "model": {
            "path": str(model_path),
            "sha256": _sha256(model_path),
            "candidate_name": artifact["candidate_name"],
            "family": artifact["family"],
            "feature_view": artifact.get(
                "feature_view",
                artifact.get("feature_set"),
            ),
            "trained_on": artifact["trained_on"],
            "train_rows": int(artifact["train_rows"]),
        },
        "prediction_counts": {
            "rows": int(len(output)),
            "predicted": int(output["predicted_logD"].notna().sum()),
            "invalid_smiles": int(output["status"].eq("invalid_smiles").sum()),
            "labeled_and_predicted": int(metric_mask.sum()),
            "label_missing": int(output["exp"].isna().sum()),
        },
        "metrics": metrics,
        "residual_quantiles": _residual_quantiles(output),
        "outputs": {
            "predictions": str(output_path),
            "largest_errors": str(largest_errors_path),
            "report": str(report_path),
            "markdown_report": str(report_markdown_path),
        },
        "status": (
            "complete"
            if output["predicted_logD"].notna().all()
            else "partial"
            if output["predicted_logD"].notna().any()
            else "failed"
        ),
    }
    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _write_markdown_report(report_markdown_path, summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--report-md",
        type=Path,
        default=None,
        help="Optional Markdown report; defaults next to --report.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=root / "models" / "phase4_best.joblib",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    report_markdown_path = (
        args.report_md
        if args.report_md is not None
        else args.report.with_suffix(".md")
    )
    summary = run_prediction(
        args.input,
        args.model,
        args.output,
        args.report,
        report_markdown_path,
    )
    metrics = summary["metrics"]
    print(
        f"Predicted {summary['prediction_counts']['predicted']}/"
        f"{summary['prediction_counts']['rows']} rows."
    )
    if metrics is not None:
        print(f"RMSE={metrics['rmse']:.6f}, MAE={metrics['mae']:.6f}")
    print(f"Predictions: {args.output.resolve()}")
    print(f"Report: {args.report.resolve()}")
    if summary["status"] == "failed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
