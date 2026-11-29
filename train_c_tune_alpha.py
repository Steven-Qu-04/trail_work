"""在 C 第一版的特征和骨架划分上，仅搜索 Ridge 的 alpha。"""

import csv
from datetime import datetime


DESCRIPTORS = ("MolLogP", "MolWt", "TPSA", "NumHDonors", "NumHAcceptors")
ALPHAS = (0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000)
REFERENCE_ALPHA = 10


def main():
    import joblib
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error
    from sklearn.preprocessing import StandardScaler

    from ridge_experiment import FINGERPRINT_SIZE, ROOT, load_features

    fp_train, desc_train, y_train = load_features("train", DESCRIPTORS)
    fp_val, desc_val, y_val = load_features("validation", DESCRIPTORS)
    scaler = StandardScaler()
    X_train = np.column_stack((fp_train, scaler.fit_transform(desc_train)))
    X_val = np.column_stack((fp_val, scaler.transform(desc_val)))

    results = []
    best_rmse = float("inf")
    for alpha in ALPHAS:
        model = Ridge(alpha=alpha)
        model.fit(X_train, y_train)
        predictions = model.predict(X_val)
        rmse = root_mean_squared_error(y_val, predictions)
        mae = mean_absolute_error(y_val, predictions)
        results.append({"alpha": alpha, "validation_rmse": rmse, "validation_mae": mae})
        # 比较完整精度。完全相同时保留先评估的较小 alpha。
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model

    reference_rmse = next(r["validation_rmse"] for r in results if r["alpha"] == REFERENCE_ALPHA)
    for row in results:
        gain = reference_rmse - row["validation_rmse"]
        row["rmse_gain_vs_alpha_10"] = gain
        row["selected"] = row["alpha"] == best_model.alpha
        print(f"alpha={row['alpha']:6g}  RMSE={row['validation_rmse']:.6f}  "
              f"MAE={row['validation_mae']:.6f}  相对 alpha=10 的 RMSE 降幅={gain:+.6f}")

    print(f"alpha=10 本次验证 RMSE={reference_rmse:.4f}，C 第一版记录为 0.8857。")
    at_boundary = best_model.alpha in (min(ALPHAS), max(ALPHAS))
    print(f"选中 alpha={best_model.alpha:g}，验证 RMSE={best_rmse:.6f}。")
    if at_boundary:
        print("选中的 alpha 位于搜索边界，当前结论仅覆盖本次候选范围。")

    # 每次搜索保留自己的模型和结果表，方便复核。
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = ROOT / "experiments" / "C_alpha" / run_id
    output.mkdir(parents=True, exist_ok=False)
    with (output / "validation_scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    joblib.dump({
        "model": best_model,
        "descriptor_scaler": scaler,
        "descriptor_names": DESCRIPTORS,
        "fingerprint_size": FINGERPRINT_SIZE,
        "validation_rmse": best_rmse,
        "selected_at_search_boundary": at_boundary,
    }, output / "ridge_c_tuned.joblib")
    print(f"结果保存在 {output}")


if __name__ == "__main__":
    main()
