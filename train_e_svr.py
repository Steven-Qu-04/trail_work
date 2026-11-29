"""E 组：使用 C 组特征，在训练集内按骨架调参，评估 RBF-SVR。"""

import csv
import json
from datetime import datetime

from train_c_tune_alpha import DESCRIPTORS


RIDGE_VALIDATION_RMSE = 0.8628850243857686
C_VALUES = (0.3, 1.0, 3.0, 10.0)
GAMMA_VALUES = (0.001, 0.01, 0.1, "scale")
N_SPLITS = 5


def main():
    import numpy as np
    from sklearn.compose import ColumnTransformer
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error
    from sklearn.model_selection import GridSearchCV, GroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR

    from ridge_experiment import FINGERPRINT_SIZE, ROOT, load_features

    fp_train, desc_train, y_train = load_features("train", DESCRIPTORS)
    x_train = np.column_stack((fp_train, desc_train))
    # load_features 已核对该 CSV 与指纹矩阵的化合物顺序。无环分子共用空字符串骨架。
    with (ROOT / "prepared" / "train.csv").open(encoding="utf-8-sig", newline="") as source:
        scaffolds = [row["scaffold"] for row in csv.DictReader(source)]

    # 与 C 一样保留原始指纹位；把描述符标准化放进 Pipeline，每折单独拟合。
    features = ColumnTransformer([
        ("fingerprints", "passthrough", slice(0, FINGERPRINT_SIZE)),
        ("descriptors", StandardScaler(), slice(FINGERPRINT_SIZE, x_train.shape[1])),
    ])
    pipeline = Pipeline([("features", features), ("svr", SVR(kernel="rbf", epsilon=0.1))])
    search = GridSearchCV(
        pipeline,
        {"svr__C": C_VALUES, "svr__gamma": GAMMA_VALUES},
        cv=GroupKFold(n_splits=N_SPLITS),
        scoring="neg_root_mean_squared_error",
        refit=True,
        error_score="raise",
        verbose=1,
    )
    search.fit(x_train, y_train, groups=scaffolds)

    # 最优参数已确定，并已在全训练集重新拟合。此时才读取原骨架验证集。
    fp_val, desc_val, y_val = load_features("validation", DESCRIPTORS)
    pred = search.predict(np.column_stack((fp_val, desc_val)))
    rmse = float(root_mean_squared_error(y_val, pred))
    gain = RIDGE_VALIDATION_RMSE - rmse
    report = {
        "n_validation": len(y_val),
        "best_C": search.best_params_["svr__C"],
        "best_gamma": search.best_params_["svr__gamma"],
        "mean_scaffold_cv_rmse": -float(search.best_score_),
        "validation_rmse": rmse,
        "validation_mae": float(mean_absolute_error(y_val, pred)),
        "ridge_validation_rmse": RIDGE_VALIDATION_RMSE,
        "rmse_gain_vs_ridge": gain,
    }
    output = ROOT / "experiments" / "E_svr" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "validation_scores.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"E 组训练集 {N_SPLITS} 折骨架交叉验证 | 最佳 C={report['best_C']} | "
          f"gamma={report['best_gamma']} | 平均 RMSE={report['mean_scaffold_cv_rmse']:.5f}")
    print(f"原骨架验证集 | Ridge RMSE={RIDGE_VALIDATION_RMSE:.5f} | "
          f"SVR RMSE={rmse:.5f} | 降幅（Ridge − SVR）={gain:+.5f} | "
          f"SVR MAE={report['validation_mae']:.5f}")
    print(f"验证结果已保存至 {report_path}")


if __name__ == "__main__":
    main()
