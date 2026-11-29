"""B、C 共用的数据读取、训练和验证流程。"""

import csv
from pathlib import Path

import joblib
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
FINGERPRINT_SIZE = 2048
ALPHA = 10.0


def load_features(split, descriptor_names, extra_functions=()):
    folder = ROOT / "prepared"
    with np.load(folder / f"{split}.npz", allow_pickle=False) as data:
        fingerprints = data["X"]
        labels = data["y"]
        ids = data["CMPD_CHEMBLID"]

    with (folder / f"{split}.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    if fingerprints.shape != (len(rows), FINGERPRINT_SIZE):
        raise ValueError(f"{split} 的指纹矩阵维度与 CSV 不符")
    if not np.array_equal(ids, [row["CMPD_CHEMBLID"] for row in rows]):
        raise ValueError(f"{split} 的 CSV 与 NPZ 化合物编号或顺序不一致")
    if not np.array_equal(labels, [float(row["exp"]) for row in rows]):
        raise ValueError(f"{split} 的 CSV 与 NPZ 标签不一致")

    functions = [getattr(Descriptors, name) for name in descriptor_names]
    functions.extend(extra_functions)
    descriptors = np.empty((len(rows), len(functions)), dtype=np.float64)
    for i, row in enumerate(rows):
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"{split} 中 {ids[i]} 的 SMILES 无法解析")
        descriptors[i] = [function(mol) for function in functions]
        if not np.isfinite(descriptors[i]).all():
            raise ValueError(f"{split} 中 {ids[i]} 的描述符包含非有限值")
    return fingerprints, descriptors, labels


def fit_and_report(group, X_train, y_train, X_val, y_val):
    model = Ridge(alpha=ALPHA)
    model.fit(X_train, y_train)
    predictions = model.predict(X_val)
    rmse = root_mean_squared_error(y_val, predictions)
    mae = mean_absolute_error(y_val, predictions)
    print(f"{group} 组 | {X_train.shape[1]} 个特征 | alpha={ALPHA:g} | "
          f"验证 RMSE={rmse:.4f} | 验证 MAE={mae:.4f}")
    return model, rmse


def run_experiment(group, descriptor_names, reference_group, reference_descriptor_count):
    fp_train, desc_train, y_train = load_features("train", descriptor_names)
    fp_val, desc_val, y_val = load_features("validation", descriptor_names)
    scaler = StandardScaler()
    X_train = np.column_stack((fp_train, scaler.fit_transform(desc_train)))
    X_val = np.column_stack((fp_val, scaler.transform(desc_val)))

    # 对照组选用相同的全部指纹位和前几个描述符，使用同一批训练和验证样本。
    width = FINGERPRINT_SIZE + reference_descriptor_count
    _, reference_rmse = fit_and_report(
        reference_group, X_train[:, :width], y_train, X_val[:, :width], y_val
    )
    model, rmse = fit_and_report(group, X_train, y_train, X_val, y_val)
    print(f"{reference_group} → {group} 验证 RMSE 降幅 = {reference_rmse - rmse:+.4f}")

    path = ROOT / f"ridge_{group.lower()}.joblib"
    joblib.dump({
        "model": model,
        "descriptor_scaler": scaler,
        "descriptor_names": descriptor_names,
        "fingerprint_size": FINGERPRINT_SIZE,
    }, path)
    print(f"{group} 组模型与标准化参数已保存至 {path}")
