"""H 组：在 G 组仅图模型的读出层拼接 D 组的三个可电离基团计数。"""

import csv
import json
import sys
from datetime import datetime
from statistics import mean, stdev

import numpy as np
import torch
from rdkit import Chem
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader

from train_d_ionizable import ACID_RULES, BASIC_RULES, count_centers
from train_g_dmpnn import (
    BATCH_SIZE, DEPTH, DMPNN, EPOCHS, HIDDEN, LR, ROOT, SEEDS, collate, encode_graph,
)


def load_split(split, queries):
    graphs, counts, targets = [], [], []
    with (ROOT / "prepared" / f"{split}.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            mol = Chem.MolFromSmiles(row["smiles"])
            target = float(row["exp"])
            if mol is None or not mol.GetNumAtoms() or not np.isfinite(target):
                raise ValueError(f"{split} 结构或标签无效：{row['CMPD_CHEMBLID']}")
            graphs.append(encode_graph(mol))
            counts.append([count_centers(mol, query=q) for q in queries])
            targets.append(target)
    return graphs, np.asarray(counts), torch.tensor(targets, dtype=torch.float32)


def make_model(atom_width, n_counts):
    model = DMPNN(atom_width, use_descriptors=False)
    if n_counts:
        # 配对模型的公共权重初始相同。新增的计数权重从零开始，参与梯度更新。
        original = model.readout[0]
        expanded = nn.Linear(original.in_features + n_counts, original.out_features)
        with torch.no_grad():
            expanded.weight[:, :original.in_features].copy_(original.weight)
            expanded.weight[:, original.in_features:].zero_()
            expanded.bias.copy_(original.bias)
        model.readout[0] = expanded
        model.use_descriptors = True
    return model


def validation_errors(train, val_loader, seed, n_counts):
    torch.manual_seed(seed)
    loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(seed))
    model = make_model(train[0][0].atoms.shape[1], n_counts)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    for _ in range(EPOCHS):
        for graph, membership, counts, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(graph, membership, counts), labels)
            loss.backward()
            optimizer.step()
    model.eval()
    errors = []
    with torch.no_grad():
        for graph, membership, counts, labels in val_loader:
            errors.append(model(graph, membership, counts).double() - labels.double())
    return torch.cat(errors).numpy()


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    rules = ACID_RULES | BASIC_RULES
    queries = []
    for name, smarts in rules.items():
        query = Chem.MolFromSmarts(smarts)
        if query is None:
            raise ValueError(f"无法解析 {name} 的 SMARTS：{smarts}")
        queries.append(query)
    train_graphs, train_counts, train_y = load_split("train", queries)
    val_graphs, val_counts, val_y = load_split("validation", queries)
    scaler = StandardScaler()
    train_x = torch.tensor(scaler.fit_transform(train_counts), dtype=torch.float32)
    val_x = torch.tensor(scaler.transform(val_counts), dtype=torch.float32)
    train = list(zip(train_graphs, train_x, train_y))
    validation = list(zip(val_graphs, val_x, val_y))
    val_loader = DataLoader(validation, batch_size=BATCH_SIZE, collate_fn=collate)

    acid = val_counts[:, :len(ACID_RULES)].any(axis=1)
    base = val_counts[:, len(ACID_RULES):].any(axis=1)
    groups = {"all": np.ones(len(validation), dtype=bool), "acid": acid, "base": base,
              "both": acid & base, "matched": acid | base, "unmatched": ~(acid | base)}
    output = ROOT / "experiments" / "H_dmpnn" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    # 同一行记录同一种子的对照和 H，只在同一批分子上做差。
    pairs = {}
    with (output / "seed_scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "group", "n", "metric", "graph_only", "graph_plus_counts", "gain"])
        for seed in SEEDS:
            print(f"H 组 | seed={seed} | 训练仅图对照", flush=True)
            control = validation_errors(train, val_loader, seed, 0)
            print(f"H 组 | seed={seed} | 训练图 + 三个基团计数", flush=True)
            augmented = validation_errors(train, val_loader, seed, len(queries))
            metrics = {"all_rmse": ("all", "RMSE", float(np.sqrt(np.mean(control**2))),
                                    float(np.sqrt(np.mean(augmented**2))))}
            for group, mask in groups.items():
                if mask.any():
                    metrics[f"{group}_mae"] = (group, "MAE", float(np.abs(control[mask]).mean()),
                                               float(np.abs(augmented[mask]).mean()))
            for key, (group, metric, a, b) in metrics.items():
                writer.writerow([seed, group, int(groups[group].sum()), metric, a, b, a - b])
                pairs.setdefault(key, []).append((a, b))
            file.flush()
            a, b = pairs["all_rmse"][-1]
            print(f"验证 RMSE | 仅图={a:.5f} | H={b:.5f} | 降幅={a-b:+.5f}", flush=True)

    report = {
        "seeds": SEEDS, "epochs": EPOCHS, "hidden": HIDDEN, "depth": DEPTH,
        "batch_size": BATCH_SIZE, "learning_rate": LR, "rules": rules,
        "n_train": len(train), "validation_group_sizes": {k: int(v.sum()) for k, v in groups.items()},
        "metrics": {},
    }
    for key, values in pairs.items():
        a, b = zip(*values)
        gains = [first - second for first, second in values]
        report["metrics"][key] = {
            "graph_only_mean": mean(a), "graph_only_sd": stdev(a),
            "H_mean": mean(b), "H_sd": stdev(b),
            "paired_gain_mean": mean(gains), "paired_gain_sd": stdev(gains),
        }
        print(f"{key} | 仅图={mean(a):.5f} ± {stdev(a):.5f} | H={mean(b):.5f} ± {stdev(b):.5f}"
              f" | 配对降幅={mean(gains):+.5f} ± {stdev(gains):.5f}")
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"H 组结果已保存至 {output}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-env"]:
        print(f"H 环境检查通过 | Python={sys.executable} | PyTorch={torch.__version__}")
    elif sys.argv[1:]:
        sys.exit("可选参数：--check-env（仅检查环境）")
    else:
        main()
