"""对比 C 与 C 加可电离基团计数，使用已有骨架验证集，固定 Ridge α=30。"""

from functools import partial

import numpy as np
from rdkit import Chem
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from ridge_experiment import load_features
from train_c_tune_alpha import DESCRIPTORS


ALPHA = 30.0
# 匹配中心均为查询的第一个原子，每个中心只计一次。兼容游离酸/盐和胺/铵。
ACID_RULES = {
    "carboxyl": "[C;X3;$([C]-[#6]),$([CH1])](=O)-[$([O;X2;H1;+0]),$([O;X1;-1])]",
    "sulfonic_acid": "[S;X4;$([S]-[#6])](=O)(=O)-[$([O;X2;H1;+0]),$([O;X1;-1])]",
}
BASIC_RULES = {
    # 氮至少连接一个碳，且所有重原子邻居均为饱和碳。涵盖一、二、三级
    # 脂肪胺及其质子化形式，排除酰胺、芳胺、磺酰胺和永久带电的季铵盐。
    "aliphatic_amine": (
        "[$([N;X3;+0]),$([N+;X4;!H0]);$([#7]-[#6]);"
        "!$([#7]~[!#6]);!$([#7]~[#6;!X4])]"
    ),
}


def count_centers(mol, *, query):
    return len({match[0] for match in mol.GetSubstructMatches(query)})


def main():
    counters = []
    for name, smarts in (ACID_RULES | BASIC_RULES).items():
        query = Chem.MolFromSmarts(smarts)
        if query is None:
            raise ValueError(f"无法解析 {name} 的 SMARTS：{smarts}")
        counters.append(partial(count_centers, query=query))

    fp_train, desc_train, y_train = load_features("train", DESCRIPTORS, counters)
    fp_val, desc_val, y_val = load_features("validation", DESCRIPTORS, counters)
    # 用原始计数划分验证子组，再用训练集拟合的均值和方差变换连续特征。
    counts = desc_val[:, len(DESCRIPTORS):]
    acid = counts[:, :len(ACID_RULES)].any(axis=1)
    base = counts[:, len(ACID_RULES):].any(axis=1)

    scaler = StandardScaler()
    x_train = np.column_stack((fp_train, scaler.fit_transform(desc_train)))
    x_val = np.column_stack((fp_val, scaler.transform(desc_val)))
    c_width = fp_train.shape[1] + len(DESCRIPTORS)
    c = Ridge(alpha=ALPHA).fit(x_train[:, :c_width], y_train)
    d = Ridge(alpha=ALPHA).fit(x_train, y_train)
    pred_c = c.predict(x_val[:, :c_width])
    pred_d = d.predict(x_val)

    print("骨架验证集 | C 与 D 均使用 alpha=30 | 降幅 = C 误差 − D 误差")
    rmse_c = root_mean_squared_error(y_val, pred_c)
    rmse_d = root_mean_squared_error(y_val, pred_d)
    print(f"总体 RMSE | C={rmse_c:.5f} | D={rmse_d:.5f} | 降幅={rmse_c-rmse_d:+.5f}")
    groups = {
        "全部": np.ones(len(y_val), dtype=bool),
        "命中酸性规则（含同时命中者）": acid,
        "命中碱性规则（含同时命中者）": base,
        "同时命中酸和碱": acid & base,
        "至少命中一类": acid | base,
        "均未命中": ~(acid | base),
    }
    print("分组 | 样本数 | C MAE | D MAE | MAE 降幅")
    for name, mask in groups.items():
        n = np.count_nonzero(mask)
        if n == 0:
            print(f"{name} | 0 | — | — | —")
            continue
        mae_c = mean_absolute_error(y_val[mask], pred_c[mask])
        mae_d = mean_absolute_error(y_val[mask], pred_d[mask])
        print(f"{name} | {n} | {mae_c:.5f} | {mae_d:.5f} | {mae_c-mae_d:+.5f}")


if __name__ == "__main__":
    main()
