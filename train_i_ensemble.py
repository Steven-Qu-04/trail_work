"""I 组：在原骨架验证集上逐分子等权融合 F 和 G（仅图）的 logD 预测。"""

import csv
import json
import sys
from datetime import datetime
from functools import partial
from statistics import mean, stdev

import numpy as np
import torch
from rdkit import Chem
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from torch import nn
from torch.utils.data import DataLoader

from ridge_experiment import ROOT, load_features
from train_c_tune_alpha import DESCRIPTORS
from train_d_ionizable import ACID_RULES, BASIC_RULES, count_centers
from train_g_dmpnn import BATCH_SIZE, DMPNN, EPOCHS, LR, SEEDS, collate, encode_graph


# F 在训练集内五折骨架交叉验证选出的参数。
F_C = 10.0
F_GAMMA = 0.01


def read_inputs(split, counters):
    fp, desc, labels = load_features(split, DESCRIPTORS, counters)
    with (ROOT / "prepared" / f"{split}.npz").open("rb") as file, np.load(file, allow_pickle=False) as data:
        ids = data["CMPD_CHEMBLID"].tolist()
    samples = []
    # 逐行对齐指纹、图、标签与输出文件中的分子编号。
    # 仅图模型仍使用 G 的批处理接口，描述符张量宽度为零。
    empty = torch.empty(0)
    with (ROOT / "prepared" / f"{split}.csv").open(encoding="utf-8-sig", newline="") as file:
        for chembl_id, label, row in zip(ids, labels, csv.DictReader(file), strict=True):
            if chembl_id != row["CMPD_CHEMBLID"] or float(row["exp"]) != label:
                raise ValueError(f"{split} 图与指纹的化合物顺序或标签不符")
            graph = encode_graph(Chem.MolFromSmiles(row["smiles"]))
            samples.append((graph, empty, torch.tensor(label, dtype=torch.float32)))
    return fp, desc, labels, ids, samples


def fit_graph_model(train, seed):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, generator=order, collate_fn=collate)
    model = DMPNN(train[0][0].atoms.shape[1], use_descriptors=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    for _ in range(EPOCHS):
        for graph, membership, empty, label in loader:
            optimizer.zero_grad()
            loss_fn(model(graph, membership, empty), label).backward()
            optimizer.step()
    model.eval()
    return model


def predict_graph(model, validation_loader):
    predictions = []
    with torch.no_grad():
        for graph, membership, empty, _ in validation_loader:
            predictions.append(model(graph, membership, empty).double())
    return torch.cat(predictions).numpy()


def scores(actual, prediction):
    return {"rmse": float(root_mean_squared_error(actual, prediction)),
            "mae": float(mean_absolute_error(actual, prediction))}


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    counters = []
    for name, smarts in (ACID_RULES | BASIC_RULES).items():
        query = Chem.MolFromSmarts(smarts)
        if query is None:
            raise ValueError(f"无法解析 {name} 的 SMARTS：{smarts}")
        counters.append(partial(count_centers, query=query))
    print("I 组 | 使用 F 的已选参数重新拟合 SVR", flush=True)
    fp, desc, train_y, _, train = read_inputs("train", counters)
    scaler = StandardScaler()
    svr = SVR(kernel="rbf", C=F_C, gamma=F_GAMMA, epsilon=0.1)
    svr.fit(np.column_stack((fp, scaler.fit_transform(desc))), train_y)
    fp, desc, val_y, ids, validation = read_inputs("validation", counters)
    pred_f = svr.predict(np.column_stack((fp, scaler.transform(desc))))
    f = scores(val_y, pred_f)
    print(f"F 验证 RMSE={f['rmse']:.5f} | MAE={f['mae']:.5f}", flush=True)
    loader = DataLoader(validation, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate)

    output = ROOT / "experiments" / "I_ensemble" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    runs = []
    with (output / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "CMPD_CHEMBLID", "exp", "F", "G_graph_only", "I_equal_weight"])
        for seed in SEEDS:
            print(f"I 组 | seed={seed} | 训练 G 仅图模型", flush=True)
            pred_g = predict_graph(fit_graph_model(train, seed), loader)
            pred_i = (pred_f + pred_g) / 2
            g, i = scores(val_y, pred_g), scores(val_y, pred_i)
            writer.writerows((seed, *row) for row in zip(ids, val_y, pred_f, pred_g, pred_i, strict=True))
            file.flush()
            run = {"seed": seed, "G_rmse": g["rmse"], "G_mae": g["mae"],
                   "I_rmse": i["rmse"], "I_mae": i["mae"],
                   "F_minus_I_rmse": f["rmse"] - i["rmse"], "G_minus_I_rmse": g["rmse"] - i["rmse"]}
            runs.append(run)
            print(f"G RMSE={g['rmse']:.5f} | I RMSE={i['rmse']:.5f} | I MAE={i['mae']:.5f} | "
                  f"F − I={run['F_minus_I_rmse']:+.5f}", flush=True)

    summary = {}
    for metric in ("G_rmse", "G_mae", "I_rmse", "I_mae", "F_minus_I_rmse", "G_minus_I_rmse"):
        values = [row[metric] for row in runs]
        avg, sd = mean(values), stdev(values)
        summary[metric] = {"mean": avg, "sample_sd": sd}
        print(f"{metric} | {avg:.5f} ± {sd:.5f}")
    wins = sum(row["F_minus_I_rmse"] > 0 for row in runs)
    report = {"F_C": F_C, "F_gamma": F_GAMMA, "F_weight": 0.5, "G_weight": 0.5,
              "n_train": len(train), "n_validation": len(ids), "F": f, "seeds": runs,
              "summary": summary, "seeds_with_lower_rmse_than_F": wins}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"I 的验证 RMSE 低于 F 的种子数：{wins}/{len(runs)} | 结果目录：{output}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-env"]:
        print(f"I 环境检查通过 | Python={sys.executable} | PyTorch={torch.__version__}")
    elif sys.argv[1:]:
        sys.exit("可选参数：--check-env（仅检查环境）")
    else:
        main()
