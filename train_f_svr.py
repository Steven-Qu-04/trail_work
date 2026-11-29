"""F 组：用 D 组特征训练 RBF-SVR，沿用 E 组的五折骨架调参方案。"""

import csv
import json
from datetime import datetime
from functools import partial

from train_c_tune_alpha import DESCRIPTORS
from train_e_svr import C_VALUES, GAMMA_VALUES, N_SPLITS


# 同一验证集的既有结果：E 来自保存的 JSON，D 来自终端输出（五位小数）。
E_RMSE = 0.8207047639328373
D_RMSE = 0.80903


def main():
    import numpy as np
    from rdkit import Chem
    from sklearn.compose import ColumnTransformer
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error
    from sklearn.model_selection import GridSearchCV, GroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR

    from ridge_experiment import FINGERPRINT_SIZE, ROOT, load_features
    from train_d_ionizable import ACID_RULES, BASIC_RULES, count_centers

    rules = ACID_RULES | BASIC_RULES
    counters = []
    for name, smarts in rules.items():
        query = Chem.MolFromSmarts(smarts)
        if query is None:
            raise ValueError(f"无法解析 {name} 的 SMARTS：{smarts}")
        counters.append(partial(count_centers, query=query))

    fp_train, desc_train, y_train = load_features("train", DESCRIPTORS, counters)
    x_train = np.column_stack((fp_train, desc_train))
    # load_features 已核对 CSV 与 NPZ 的化合物顺序。沿用 E 对空骨架的分组。
    with (ROOT / "prepared" / "train.csv").open(encoding="utf-8-sig", newline="") as source:
        scaffolds = [row["scaffold"] for row in csv.DictReader(source)]

    # 指纹保持 0/1；每折仅用该折训练分子标准化五个描述符和三个计数。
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
    print(f"F 组 | {x_train.shape[1]} 个特征 | 开始训练集骨架交叉验证", flush=True)
    search.fit(x_train, y_train, groups=scaffolds)

    # 选参和全训练集重拟合结束后，再评估项目原有的骨架验证集。
    fp_val, desc_val, y_val = load_features("validation", DESCRIPTORS, counters)
    pred = search.predict(np.column_stack((fp_val, desc_val)))
    rmse = float(root_mean_squared_error(y_val, pred))
    mae = float(mean_absolute_error(y_val, pred))
    report = {
        "descriptor_names": [*DESCRIPTORS, *rules],
        "fingerprint_size": FINGERPRINT_SIZE,
        "n_validation": len(y_val),
        "best_C": search.best_params_["svr__C"],
        "best_gamma": search.best_params_["svr__gamma"],
        "mean_scaffold_cv_rmse": -float(search.best_score_),
        "validation_rmse": rmse,
        "validation_mae": mae,
        "E_validation_rmse": E_RMSE,
        "D_validation_rmse": D_RMSE,
        "rmse_gain_vs_E": E_RMSE - rmse,
        "rmse_gain_vs_D": D_RMSE - rmse,
    }
    output = ROOT / "experiments" / "F_svr" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "validation_scores.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"F 组训练集 {N_SPLITS} 折骨架交叉验证 | 最佳 C={report['best_C']} | "
          f"gamma={report['best_gamma']} | 平均 RMSE={report['mean_scaffold_cv_rmse']:.5f}")
    print(f"原骨架验证集 | F RMSE={rmse:.5f} | F MAE={mae:.5f}")
    print(f"RMSE 降幅 | E − F={E_RMSE-rmse:+.5f} | D − F={D_RMSE-rmse:+.5f}")
    print(f"验证结果已保存至 {report_path}")


if __name__ == "__main__":
    main()
