"""Stage-four multi-view molecular model experiments.

The improvement combines Morgan substructure bits, RDKit descriptors, and a
deterministic WL-style graph fingerprint inspired by iterative neighborhood
refinement in graph kernels. It remains a lightweight scikit-learn model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import build_feature_matrices, feature_manifest
from src.graph_features import WL_BITS, WL_RADIUS, wl_graph_fingerprints
from src.train import regression_metrics

REQUIRED_COLUMNS = ("CMPD_CHEMBLID", "exp", "smiles")
SEED = 42


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    feature_view: str
    parameters: dict[str, Any]
    rationale: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _candidate_grid() -> list[Candidate]:
    best_hgb_parameters = {
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 1.0,
        "early_stopping": False,
        "random_state": SEED,
    }
    return [
        Candidate(
            name="hgb_hybrid_default",
            family="hist_gradient_boosting",
            feature_view="morgan_wl_desc",
            parameters=best_hgb_parameters,
            rationale="Three-view fusion with the stage-three HGB settings.",
        ),
        Candidate(
            name="hgb_hybrid_regularized",
            family="hist_gradient_boosting",
            feature_view="morgan_wl_desc",
            parameters={
                "learning_rate": 0.03,
                "max_iter": 400,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 30,
                "l2_regularization": 10.0,
                "early_stopping": False,
                "random_state": SEED,
            },
            rationale="Increase regularization to reduce train-valid gap.",
        ),
        Candidate(
            name="hgb_wl_desc",
            family="hist_gradient_boosting",
            feature_view="wl_desc",
            parameters=best_hgb_parameters,
            rationale="Test whether graph-neighborhood hashes complement descriptors.",
        ),
        Candidate(
            name="extra_trees_hybrid",
            family="extra_trees",
            feature_view="morgan_wl_desc",
            parameters={
                "n_estimators": 120,
                "max_features": "sqrt",
                "min_samples_leaf": 1,
                "max_depth": None,
                "random_state": SEED,
                "n_jobs": 1,
            },
            rationale="Randomized tree ensemble on the fused representation.",
        ),
        Candidate(
            name="hgb_hybrid_absolute_loss",
            family="hist_gradient_boosting",
            feature_view="morgan_wl_desc",
            parameters={
                **best_hgb_parameters,
                "loss": "absolute_error",
            },
            rationale="Robust loss may reduce the impact of extreme logD values.",
        ),
    ]


def _make_model(candidate: Candidate) -> Any:
    if candidate.family == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(**candidate.parameters)
    if candidate.family == "extra_trees":
        return ExtraTreesRegressor(**candidate.parameters)
    raise ValueError(f"Unknown candidate family: {candidate.family}")


def _build_feature_views(
    smiles: list[str],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    base = build_feature_matrices(smiles)
    graph = wl_graph_fingerprints(smiles)
    return (
        {
            "morgan": base["morgan"],
            "descriptors": base["descriptors"],
            "wl": graph,
            "wl_desc": np.hstack([graph, base["descriptors"]]),
            "morgan_wl_desc": np.hstack(
                [base["morgan"], graph, base["descriptors"]]
            ),
        },
        {
            **feature_manifest(),
            "wl_radius": WL_RADIUS,
            "wl_bits": WL_BITS,
            "hybrid_feature_count": int(
                base["morgan"].shape[1] + graph.shape[1] + base["descriptors"].shape[1]
            ),
        },
    )


def _prepare_view(
    features: dict[str, np.ndarray],
    view_name: str,
    imputer: SimpleImputer | None,
    *,
    fit: bool,
) -> tuple[np.ndarray, SimpleImputer | None]:
    descriptors = features["descriptors"]
    if fit:
        imputer = SimpleImputer(strategy="median")
        descriptors = imputer.fit_transform(descriptors)
    else:
        if imputer is None:
            raise ValueError("Descriptor imputer is required for prediction.")
        descriptors = imputer.transform(descriptors)

    if view_name == "wl_desc":
        return np.hstack([features["wl"], descriptors]), imputer
    if view_name == "morgan_wl_desc":
        return np.hstack(
            [features["morgan"], features["wl"], descriptors]
        ), imputer
    raise ValueError(f"Unknown feature view: {view_name}")


def _write_markdown(
    path: Path,
    summary: dict[str, Any],
) -> None:
    comparison = pd.DataFrame(summary["candidates"])
    baseline = summary["baseline"]
    best = summary["selected_model"]
    lines = [
        "# 阶段四：文献启发的多视角改进模型",
        "",
        "阶段四仍使用固定的 scaffold 训练/验证/测试划分。所有模型只在训练集"
        "拟合，只用验证集比较；测试集没有读取。",
        "",
        "## 文献思路",
        "",
        "- Bemis 和 Murcko 的分子骨架工作支持按核心骨架评价泛化；",
        "- MoleculeNet 使用 scaffold split 评价新骨架泛化；",
        "- Weisfeiler-Lehman 图核通过多轮邻域标签更新描述图结构；",
        "- D-MPNN 使用有向键消息传递学习分子表示。",
        "",
        "本阶段没有复现完整 GNN，而是抽取“迭代聚合邻域信息”的小思路，"
        "构造确定性的 WL 图哈希，再与 Morgan 指纹和 RDKit 描述符融合。",
        "",
        "## 模型比较",
        "",
        "| 模型 | 特征视角 | 验证 RMSE | 验证 MAE | 验证 R² | 训练 RMSE |",
        "|---|---|---:|---:|---:|---:|",
        f"| {baseline['name']} | stage3_baseline | {baseline['valid_rmse']:.4f} | "
        f"{baseline['valid_mae']:.4f} | {baseline['valid_r2']:.4f} | "
        f"{baseline['train_rmse']:.4f} |",
    ]
    for row in comparison.sort_values("valid_rmse").itertuples(index=False):
        lines.append(
            f"| {row.name} | {row.feature_view} | {row.valid_rmse:.4f} | "
            f"{row.valid_mae:.4f} | {row.valid_r2:.4f} | "
            f"{row.train_rmse:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 最终选择",
            "",
            f"- 选择模型：`{best['name']}`",
            f"- 来源：`{best['source']}`",
            f"- 验证 RMSE：{best['valid_metrics']['rmse']:.4f}",
            f"- 相对阶段三验证 RMSE 的变化："
            f"{summary['analysis']['relative_change_vs_baseline']:.2%}",
        ]
    )
    if best["source"] == "stage3_baseline":
        lines.append(
            "- 阶段四候选没有优于阶段三 baseline；保留 baseline 作为当前最佳模型。"
        )
    else:
        lines.append(
            "- 阶段四候选优于阶段三 baseline；采用新的多视角模型。"
        )
    lines.extend(
        [
            "",
            "## 解释与限制",
            "",
            "- 多视角特征不是完整图神经网络，不能声称复现 D-MPNN；",
            "- WL 和图模型只借鉴邻域聚合思想；",
            "- 验证集仍然可能因多候选比较而略显乐观；",
            "- 测试集保留到模型方案冻结后的最终评估。",
            "",
            "## 输出",
            "",
            "- `model_comparison.csv`：所有阶段四候选和 baseline；",
            "- `valid_predictions.csv`：最终选择模型的验证预测；",
            "- `model_selection.json`：完整摘要；",
            "- `models/phase4_best.joblib`：最终模型 artifact。",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_improved(
    train_path: Path,
    valid_path: Path,
    baseline_summary_path: Path,
    baseline_predictions_path: Path,
    baseline_model_path: Path,
    output_dir: Path,
    model_output: Path,
) -> dict[str, Any]:
    train = pd.read_csv(train_path)
    valid = pd.read_csv(valid_path)
    baseline_summary = json.loads(
        baseline_summary_path.read_text(encoding="utf-8")
    )
    baseline_predictions = pd.read_csv(baseline_predictions_path)
    if set(train["smiles"]) & set(valid["smiles"]):
        raise ValueError("Train and validation SMILES overlap.")
    if baseline_summary["input"]["test_used"] is not False:
        raise ValueError("Stage-three baseline did not preserve the test-set policy.")

    output_dir.mkdir(parents=True, exist_ok=True)
    model_output.parent.mkdir(parents=True, exist_ok=True)

    feature_start = time.perf_counter()
    train_features, feature_details = _build_feature_views(train["smiles"].tolist())
    valid_features, _ = _build_feature_views(valid["smiles"].tolist())
    imputer = SimpleImputer(strategy="median").fit(
        train_features["descriptors"]
    )
    feature_seconds = time.perf_counter() - feature_start

    y_train = train["exp"].to_numpy(dtype=float)
    y_valid = valid["exp"].to_numpy(dtype=float)
    candidate_rows: list[dict[str, Any]] = []
    fitted: dict[str, dict[str, Any]] = {}

    for candidate in _candidate_grid():
        start = time.perf_counter()
        X_train, _ = _prepare_view(
            train_features,
            candidate.feature_view,
            imputer,
            fit=True,
        )
        X_valid, _ = _prepare_view(
            valid_features,
            candidate.feature_view,
            imputer,
            fit=False,
        )
        model = _make_model(candidate)
        model.fit(X_train, y_train)
        train_predictions = model.predict(X_train)
        valid_predictions = model.predict(X_valid)
        train_metrics = regression_metrics(y_train, train_predictions)
        valid_metrics = regression_metrics(y_valid, valid_predictions)
        elapsed = time.perf_counter() - start
        candidate_rows.append(
            {
                "name": candidate.name,
                "family": candidate.family,
                "feature_view": candidate.feature_view,
                "parameters": candidate.parameters,
                "rationale": candidate.rationale,
                "train_rmse": train_metrics["rmse"],
                "train_mae": train_metrics["mae"],
                "train_r2": train_metrics["r2"],
                "valid_rmse": valid_metrics["rmse"],
                "valid_mae": valid_metrics["mae"],
                "valid_r2": valid_metrics["r2"],
                "valid_pearson": valid_metrics["pearson"],
                "valid_spearman": valid_metrics["spearman"],
                "valid_max_abs_error": valid_metrics["max_abs_error"],
                "fit_and_predict_seconds": elapsed,
            }
        )
        fitted[candidate.name] = {
            "candidate": candidate,
            "model": model,
            "descriptor_imputer": imputer,
            "train_metrics": train_metrics,
            "valid_metrics": valid_metrics,
            "valid_predictions": valid_predictions,
        }

    stage4_best_row = min(
        candidate_rows,
        key=lambda row: (row["valid_rmse"], row["name"]),
    )
    baseline_best = baseline_summary["best_candidate"]
    baseline_row = {
        "name": baseline_best["name"],
        "family": baseline_best["family"],
        "feature_view": baseline_best["feature_set"],
        "parameters": baseline_best["parameters"],
        "rationale": "Stage-three validation-selected baseline.",
        "train_rmse": baseline_best["train_metrics"]["rmse"],
        "train_mae": baseline_best["train_metrics"]["mae"],
        "train_r2": baseline_best["train_metrics"]["r2"],
        "valid_rmse": baseline_best["valid_metrics"]["rmse"],
        "valid_mae": baseline_best["valid_metrics"]["mae"],
        "valid_r2": baseline_best["valid_metrics"]["r2"],
        "valid_pearson": baseline_best["valid_metrics"]["pearson"],
        "valid_spearman": baseline_best["valid_metrics"]["spearman"],
        "valid_max_abs_error": baseline_best["valid_metrics"]["max_abs_error"],
        "fit_and_predict_seconds": None,
    }

    if stage4_best_row["valid_rmse"] < baseline_row["valid_rmse"]:
        selected_name = stage4_best_row["name"]
        selected_source = "stage4_candidate"
        selected_fit = fitted[selected_name]
        selected_candidate: Candidate = selected_fit["candidate"]
        best_predictions = selected_fit["valid_predictions"]
        artifact = {
            "model": selected_fit["model"],
            "candidate_name": selected_candidate.name,
            "family": selected_candidate.family,
            "feature_view": selected_candidate.feature_view,
            "parameters": selected_candidate.parameters,
            "descriptor_imputer": imputer,
            "features": feature_details,
            "trained_on": "train.csv only",
            "train_rows": int(len(train)),
            "seed": SEED,
        }
        joblib.dump(artifact, model_output)
        selected_metrics = selected_fit["valid_metrics"]
    else:
        selected_name = baseline_row["name"]
        selected_source = "stage3_baseline"
        best_predictions = baseline_predictions.sort_values(
            "CMPD_CHEMBLID"
        )["y_pred"].to_numpy(dtype=float)
        shutil.copyfile(baseline_model_path, model_output)
        selected_metrics = baseline_best["valid_metrics"]

    validation_output = valid[["CMPD_CHEMBLID", "exp", "smiles"]].copy()
    validation_output = validation_output.rename(columns={"exp": "y_true"})
    validation_output["y_pred"] = best_predictions
    validation_output["residual"] = (
        validation_output["y_true"] - validation_output["y_pred"]
    )
    validation_output["abs_error"] = validation_output["residual"].abs()
    validation_output = validation_output.sort_values(
        "abs_error", ascending=False
    )

    comparison = pd.DataFrame(candidate_rows)
    comparison.to_csv(
        output_dir / "model_comparison.csv", index=False, encoding="utf-8"
    )
    validation_output.to_csv(
        output_dir / "valid_predictions.csv", index=False, encoding="utf-8"
    )
    validation_output.head(20).to_csv(
        output_dir / "largest_valid_errors.csv",
        index=False,
        encoding="utf-8",
    )

    summary: dict[str, Any] = {
        "input": {
            "train_path": str(train_path.resolve()),
            "train_sha256": _sha256(train_path),
            "valid_path": str(valid_path.resolve()),
            "valid_sha256": _sha256(valid_path),
            "baseline_summary": str(baseline_summary_path.resolve()),
            "test_used": False,
        },
        "literature": {
            "molecule_net": {
                "title": "MoleculeNet: a benchmark for molecular machine learning",
                "doi": "10.1039/C7SC02664A",
                "idea_used": "Scaffold-based evaluation of unseen molecular cores.",
            },
            "wl_graph_kernel": {
                "title": "Weisfeiler-Lehman Graph Kernels",
                "venue": "Journal of Machine Learning Research, 2011",
                "idea_used": "Iterative neighborhood-label refinement.",
            },
            "dmpnn": {
                "title": "Analyzing Learned Molecular Representations for Property Prediction",
                "doi": "10.1021/acs.jcim.9b00237",
                "idea_used": "Message-passing intuition only; full D-MPNN was not reproduced.",
            },
        },
        "features": {
            **feature_details,
            "extraction_seconds": feature_seconds,
        },
        "baseline": baseline_row,
        "candidates": candidate_rows,
        "selected_model": {
            "name": selected_name,
            "source": selected_source,
            "valid_metrics": selected_metrics,
        },
        "analysis": {
            "relative_change_vs_baseline": (
                (
                    baseline_row["valid_rmse"]
                    - float(selected_metrics["rmse"])
                )
                / baseline_row["valid_rmse"]
            )
        },
        "compute": {
            "device": "CPU",
            "gpu_used": False,
            "deep_learning_framework": None,
            "implementation": "RDKit + scikit-learn",
        },
        "model_artifact": str(model_output.resolve()),
        "test_policy": "No test data was read or evaluated in phase four.",
    }
    (output_dir / "model_selection.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "model_selection.md", summary)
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
        "--baseline-summary",
        type=Path,
        default=root / "outputs" / "phase3" / "model_selection.json",
    )
    parser.add_argument(
        "--baseline-predictions",
        type=Path,
        default=root / "outputs" / "phase3" / "valid_predictions.csv",
    )
    parser.add_argument(
        "--baseline-model",
        type=Path,
        default=root / "models" / "phase3_best.joblib",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "outputs" / "phase4",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=root / "models" / "phase4_best.joblib",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    summary = train_improved(
        args.train,
        args.valid,
        args.baseline_summary,
        args.baseline_predictions,
        args.baseline_model,
        args.output_dir,
        args.model_output,
    )
    selected = summary["selected_model"]
    print(
        f"Selected model: {selected['name']} "
        f"from {selected['source']} "
        f"(valid RMSE={selected['valid_metrics']['rmse']:.4f})."
    )
    print(f"Outputs: {args.output_dir.resolve()}")
    print(f"Model: {args.model_output.resolve()}")
    print("Test data was not read or evaluated.")


if __name__ == "__main__":
    main()
