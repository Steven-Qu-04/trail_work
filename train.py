"""使用预处理好的 Morgan 指纹训练 logD 岭回归基线。"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


ROOT = Path(__file__).resolve().parent
ALPHAS = (0.1, 1.0, 10.0, 100.0)


def load_split(name):
    # preprocess.py 已经按骨架划分数据。X 是指纹，y 是实验测得的 logD。
    path = ROOT / "prepared" / f"{name}.npz"
    with np.load(path, allow_pickle=False) as data:
        return data["X"].astype(np.float64), data["y"]


def main():
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("validation")

    # 给每个验证分子预测同一个训练集均值，作为比较起点。
    mean_prediction = np.full(y_val.shape, y_train.mean())
    mean_rmse = root_mean_squared_error(y_val, mean_prediction)
    print(f"训练集均值预测的验证 RMSE = {mean_rmse:.4f}")

    best_model = None
    best_rmse = np.inf
    for alpha in ALPHAS:
        model = Ridge(alpha=alpha)
        model.fit(X_train, y_train)
        prediction = model.predict(X_val)
        rmse = root_mean_squared_error(y_val, prediction)
        mae = mean_absolute_error(y_val, prediction)
        print(f"alpha={alpha:g}  验证 RMSE={rmse:.4f}  验证 MAE={mae:.4f}")
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model

    model_path = ROOT / "morgan_ridge.joblib"
    joblib.dump(best_model, model_path)
    print(f"选定 alpha={best_model.alpha:g}，验证 RMSE={best_rmse:.4f}")
    print(f"模型已保存到 {model_path}")


if __name__ == "__main__":
    main()
