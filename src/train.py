"""Train and select classical baselines using train and validation data only."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (
    DESCRIPTOR_NAMES,
    MORGAN_BITS,
    MORGAN_RADIUS,
    build_feature_matrices,
    feature_manifest,
)

REQUIRED_COLUMNS = ("CMPD_CHEMBLID", "exp", "smiles")
SEED = 42


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    feature_set: str
    parameters: dict[str, Any]
    scale_descriptors: bool = False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ids_sha256(values: pd.Series) -> str:
    text = "\n".join(sorted(values.astype(str))) + "\n"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float | None]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.size < 2 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        pearson = None
        spearman = None
    else:
        pearson_value = float(np.corrcoef(y_true, y_pred)[0, 1])
        spearman_value = float(spearmanr(y_true, y_pred).statistic)
        pearson = pearson_value if np.isfinite(pearson_value) else None
        spearman = spearman_value if np.isfinite(spearman_value) else None
    residuals = y_true - y_pred
    r2 = float(r2_score(y_true, y_pred)) if y_true.size >= 2 else None
    residual_std = (
        float(np.std(residuals, ddof=1))
        if y_true.size >= 2
        else None
    )
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": r2,
        "pearson": pearson,
        "spearman": spearman,
        "max_abs_error": float(np.max(np.abs(residuals))),
        "residual_mean": float(np.mean(residuals)),
        "residual_std": residual_std,
    }


def _candidate_grid() -> list[Candidate]:
    candidates: list[Candidate] = [
        Candidate(
            name="mean_predictor",
            family="dummy",
            feature_set="morgan",
            parameters={"strategy": "mean"},
        )
    ]
    for alpha in (0.1, 1.0, 10.0, 30.0, 100.0, 300.0, 1000.0):
        candidates.append(
            Candidate(
                name=f"ridge_morgan_alpha_{alpha:g}",
                family="ridge",
                feature_set="morgan",
                parameters={"alpha": alpha},
            )
        )
        candidates.append(
            Candidate(
                name=f"ridge_combined_alpha_{alpha:g}",
                family="ridge",
                feature_set="combined",
                parameters={"alpha": alpha},
                scale_descriptors=True,
            )
        )

    candidates.extend(
        [
            Candidate(
                name="random_forest_combined_sqrt",
                family="random_forest",
                feature_set="combined",
                parameters={
                    "n_estimators": 300,
                    "max_features": "sqrt",
                    "min_samples_leaf": 1,
                    "max_depth": None,
                    "random_state": SEED,
                    "n_jobs": 1,
                },
            ),
            Candidate(
                name="random_forest_combined_0.2",
                family="random_forest",
                feature_set="combined",
                parameters={
                    "n_estimators": 300,
                    "max_features": 0.2,
                    "min_samples_leaf": 2,
                    "max_depth": None,
                    "random_state": SEED,
                    "n_jobs": 1,
                },
            ),
            Candidate(
                name="hist_gradient_boosting_lr_0.05",
                family="hist_gradient_boosting",
                feature_set="combined",
                parameters={
                    "learning_rate": 0.05,
                    "max_iter": 300,
                    "max_leaf_nodes": 31,
                    "min_samples_leaf": 20,
                    "l2_regularization": 1.0,
                    "early_stopping": False,
                    "random_state": SEED,
                },
            ),
            Candidate(
                name="hist_gradient_boosting_lr_0.1",
                family="hist_gradient_boosting",
                feature_set="combined",
                parameters={
                    "learning_rate": 0.1,
                    "max_iter": 200,
                    "max_leaf_nodes": 15,
                    "min_samples_leaf": 20,
                    "l2_regularization": 1.0,
                    "early_stopping": False,
                    "random_state": SEED,
                },
            ),
            Candidate(
                name="hist_gradient_boosting_regularized",
                family="hist_gradient_boosting",
                feature_set="combined",
                parameters={
                    "learning_rate": 0.03,
                    "max_iter": 400,
                    "max_leaf_nodes": 15,
                    "min_samples_leaf": 30,
                    "l2_regularization": 10.0,
                    "early_stopping": False,
                    "random_state": SEED,
                },
            ),
        ]
    )
    return candidates


def _make_model(candidate: Candidate) -> Any:
    if candidate.family == "dummy":
        return DummyRegressor(**candidate.parameters)
    if candidate.family == "ridge":
        return Ridge(**candidate.parameters)
    if candidate.family == "random_forest":
        return RandomForestRegressor(**candidate.parameters)
    if candidate.family == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(**candidate.parameters)
    raise ValueError(f"Unknown candidate family: {candidate.family}")


def _prepare_features(
    matrices: dict[str, np.ndarray],
    candidate: Candidate,
    *,
    descriptor_imputer: SimpleImputer | None = None,
    descriptor_scaler: StandardScaler | None = None,
    fit: bool,
) -> tuple[np.ndarray, SimpleImputer | None, StandardScaler | None]:
    if candidate.feature_set == "morgan":
        return matrices["morgan"], None, None

    descriptors = matrices["descriptors"]
    if fit:
        descriptor_imputer = SimpleImputer(strategy="median")
        descriptors = descriptor_imputer.fit_transform(descriptors)
        if candidate.scale_descriptors:
            descriptor_scaler = StandardScaler()
            descriptors = descriptor_scaler.fit_transform(descriptors)
    else:
        if descriptor_imputer is None:
            raise ValueError("Descriptor imputer is required for this candidate.")
        descriptors = descriptor_imputer.transform(descriptors)
        if candidate.scale_descriptors:
            if descriptor_scaler is None:
                raise ValueError("Descriptor scaler is required for this candidate.")
            descriptors = descriptor_scaler.transform(descriptors)

    return (
        np.hstack([matrices["morgan"], descriptors]),
        descriptor_imputer,
        descriptor_scaler,
    )


def _write_markdown_report(path: Path, summary: dict[str, Any]) -> None:
    comparison = pd.DataFrame(summary["candidates"])
    best = summary["best_candidate"]
    lines = [
        "# 阶段三：经典 baseline 模型选择报告",
        "",
        "所有候选模型只在训练集上拟合，并使用验证集选择最终方案。",
        "本阶段没有读取或评估测试集。",
        "",
        "## 数据",
        "",
        f"- 训练集：{summary['data']['train_rows']} 行",
        f"- 验证集：{summary['data']['valid_rows']} 行",
        f"- 测试集：未读取",
        f"- 计算设备：{summary['compute']['device']}",
        f"- GPU 使用：{summary['compute']['gpu_used']}",
        f"- 深度学习框架：{summary['compute']['deep_learning_framework']}",
        "",
        "## 模型选择结果",
        "",
        "| 模型 | 验证 RMSE | 验证 MAE | 验证 R² | Spearman | 训练 RMSE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in comparison.sort_values("valid_rmse").itertuples(index=False):
        lines.append(
            f"| {row.name} | {row.valid_rmse:.4f} | {row.valid_mae:.4f} | "
            f"{row.valid_r2:.4f} | {row.valid_spearman:.4f} | "
            f"{row.train_rmse:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 最终选择",
            "",
            f"- 模型：`{best['name']}`",
            f"- 特征：`{best['feature_set']}`",
            f"- 参数：`{json.dumps(best['parameters'], ensure_ascii=False)}`",
            f"- 验证 RMSE：{best['valid_metrics']['rmse']:.4f}",
            f"- 验证 MAE：{best['valid_metrics']['mae']:.4f}",
            f"- 验证 R²：{best['valid_metrics']['r2']:.4f}",
            "",
            "## 解释",
            "",
            "- 均值预测器提供最低性能下限；",
            "- Ridge 检验 Morgan 指纹中的线性信息；",
            "- 随机森林和梯度提升检验非线性和特征组合；",
            "- 最终模型由验证集 RMSE 最小者决定；",
            "- 测试集必须等到模型方案冻结后才能使用。",
            "",
            "## 基线与泛化分析",
            "",
            f"- 均值预测器验证 RMSE："
            f"{summary['analysis']['mean_valid_rmse']:.4f}；",
            f"- 最佳模型验证 RMSE："
            f"{best['valid_metrics']['rmse']:.4f}；",
            f"- 相对均值预测器的 RMSE 降低："
            f"{summary['analysis']['relative_rmse_improvement']:.2%}；",
            f"- 最佳模型训练/验证 RMSE 差距："
            f"{summary['analysis']['train_valid_rmse_gap']:.4f}；",
            "- 训练误差明显低于验证误差，说明模型存在过拟合风险；",
            "- 由于验证集来自未见骨架，该结果更适合作为后续改进的基准。",
            "",
            "## 输出文件",
            "",
            "- `model_comparison.csv`：所有候选模型和指标；",
            "- `valid_predictions.csv`：最佳模型的验证集预测；",
            "- `largest_valid_errors.csv`：验证集最大误差样本；",
            "- `model_selection.json`：完整机器可读摘要；",
            "- 模型文件：`models/phase3_best.joblib`。",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_baselines(
    train_path: Path,
    valid_path: Path,
    output_dir: Path,
    model_output: Path,
) -> dict[str, Any]:
    train = pd.read_csv(train_path)
    valid = pd.read_csv(valid_path)
    for name, frame in (("train", train), ("valid", valid)):
        missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
        if missing:
            raise ValueError(f"{name} is missing columns: {missing}")
        if frame[list(REQUIRED_COLUMNS)].isna().any().any():
            raise ValueError(f"{name} contains missing values.")
    if set(train["smiles"]) & set(valid["smiles"]):
        raise ValueError("Train and validation SMILES overlap.")

    output_dir.mkdir(parents=True, exist_ok=True)
    model_output.parent.mkdir(parents=True, exist_ok=True)

    feature_start = time.perf_counter()
    train_features = build_feature_matrices(train["smiles"].tolist())
    valid_features = build_feature_matrices(valid["smiles"].tolist())
    feature_seconds = time.perf_counter() - feature_start

    y_train = train["exp"].to_numpy(dtype=float)
    y_valid = valid["exp"].to_numpy(dtype=float)
    candidate_rows: list[dict[str, Any]] = []
    fitted_candidates: dict[str, dict[str, Any]] = {}

    for candidate in _candidate_grid():
        run_start = time.perf_counter()
        X_train, descriptor_imputer, descriptor_scaler = _prepare_features(
            train_features,
            candidate,
            fit=True,
        )
        X_valid, _, _ = _prepare_features(
            valid_features,
            candidate,
            descriptor_imputer=descriptor_imputer,
            descriptor_scaler=descriptor_scaler,
            fit=False,
        )
        model = _make_model(candidate)
        model.fit(X_train, y_train)
        train_predictions = model.predict(X_train)
        valid_predictions = model.predict(X_valid)
        train_metrics = regression_metrics(y_train, train_predictions)
        valid_metrics = regression_metrics(y_valid, valid_predictions)
        fit_seconds = time.perf_counter() - run_start

        candidate_row = {
            "name": candidate.name,
            "family": candidate.family,
            "feature_set": candidate.feature_set,
            "parameters": candidate.parameters,
            "scale_descriptors": candidate.scale_descriptors,
            "train_rows": int(len(train)),
            "valid_rows": int(len(valid)),
            "train_rmse": train_metrics["rmse"],
            "train_mae": train_metrics["mae"],
            "train_r2": train_metrics["r2"],
            "valid_rmse": valid_metrics["rmse"],
            "valid_mae": valid_metrics["mae"],
            "valid_r2": valid_metrics["r2"],
            "valid_pearson": valid_metrics["pearson"],
            "valid_spearman": valid_metrics["spearman"],
            "valid_max_abs_error": valid_metrics["max_abs_error"],
            "fit_and_predict_seconds": fit_seconds,
        }
        candidate_rows.append(candidate_row)
        fitted_candidates[candidate.name] = {
            "candidate": candidate,
            "model": model,
            "descriptor_imputer": descriptor_imputer,
            "descriptor_scaler": descriptor_scaler,
            "train_metrics": train_metrics,
            "valid_metrics": valid_metrics,
            "valid_predictions": valid_predictions,
        }

    best_name = min(
        candidate_rows,
        key=lambda row: (row["valid_rmse"], row["name"]),
    )["name"]
    best = fitted_candidates[best_name]
    best_candidate: Candidate = best["candidate"]

    valid_predictions = valid[
        ["CMPD_CHEMBLID", "exp", "smiles"]
    ].copy()
    valid_predictions = valid_predictions.rename(columns={"exp": "y_true"})
    valid_predictions["y_pred"] = best["valid_predictions"]
    valid_predictions["residual"] = (
        valid_predictions["y_true"] - valid_predictions["y_pred"]
    )
    valid_predictions["abs_error"] = valid_predictions["residual"].abs()
    valid_predictions = valid_predictions.sort_values(
        "abs_error", ascending=False
    )

    comparison = pd.DataFrame(candidate_rows)
    comparison.to_csv(
        output_dir / "model_comparison.csv", index=False, encoding="utf-8"
    )
    valid_predictions.to_csv(
        output_dir / "valid_predictions.csv", index=False, encoding="utf-8"
    )
    valid_predictions.head(20).to_csv(
        output_dir / "largest_valid_errors.csv",
        index=False,
        encoding="utf-8",
    )

    artifact = {
        "model": best["model"],
        "candidate_name": best_candidate.name,
        "family": best_candidate.family,
        "feature_set": best_candidate.feature_set,
        "parameters": best_candidate.parameters,
        "scale_descriptors": best_candidate.scale_descriptors,
        "descriptor_imputer": best["descriptor_imputer"],
        "descriptor_scaler": best["descriptor_scaler"],
        "feature_manifest": feature_manifest(),
        "trained_on": "train.csv only",
        "train_rows": int(len(train)),
        "train_ids_sha256": _ids_sha256(train["CMPD_CHEMBLID"]),
        "seed": SEED,
    }
    joblib.dump(artifact, model_output)

    best_row = next(
        row for row in candidate_rows if row["name"] == best_name
    )
    mean_row = next(
        row for row in candidate_rows if row["name"] == "mean_predictor"
    )
    analysis = {
        "mean_valid_rmse": mean_row["valid_rmse"],
        "best_valid_rmse": best_row["valid_rmse"],
        "relative_rmse_improvement": (
            (mean_row["valid_rmse"] - best_row["valid_rmse"])
            / mean_row["valid_rmse"]
        ),
        "train_valid_rmse_gap": (
            best_row["valid_rmse"] - best_row["train_rmse"]
        ),
    }
    summary: dict[str, Any] = {
        "input": {
            "train_path": str(train_path.resolve()),
            "train_sha256": _sha256(train_path),
            "valid_path": str(valid_path.resolve()),
            "valid_sha256": _sha256(valid_path),
            "test_used": False,
        },
        "data": {
            "train_rows": int(len(train)),
            "valid_rows": int(len(valid)),
            "train_valid_smiles_overlap": int(
                len(set(train["smiles"]) & set(valid["smiles"]))
            ),
        },
        "features": {
            **feature_manifest(),
            "extraction_seconds": feature_seconds,
        },
        "seed": SEED,
        "compute": {
            "device": "CPU",
            "gpu_used": False,
            "deep_learning_framework": None,
            "implementation": "RDKit + scikit-learn",
        },
        "candidates": candidate_rows,
        "best_candidate": {
            **best_row,
            "train_metrics": best["train_metrics"],
            "valid_metrics": best["valid_metrics"],
        },
        "analysis": analysis,
        "model_artifact": str(model_output.resolve()),
        "test_policy": "No test data was read or evaluated in phase three.",
    }
    (output_dir / "model_selection.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _write_markdown_report(output_dir / "model_selection.md", summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        type=Path,
        default=root / "outputs" / "phase2" / "train.csv",
    )
    parser.add_argument(
        "--valid",
        type=Path,
        default=root / "outputs" / "phase2" / "valid.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "outputs" / "phase3",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=root / "models" / "phase3_best.joblib",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    summary = train_baselines(
        args.train,
        args.valid,
        args.output_dir,
        args.model_output,
    )
    best = summary["best_candidate"]
    print(
        f"Best candidate: {best['name']} "
        f"(valid RMSE={best['valid_metrics']['rmse']:.4f})."
    )
    print(f"Outputs: {args.output_dir.resolve()}")
    print(f"Model: {args.model_output.resolve()}")
    print("Test data was not read or evaluated.")


if __name__ == "__main__":
    main()
