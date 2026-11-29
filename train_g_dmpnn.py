"""G 组：在原骨架划分上配对比较 D-MPNN 与 D-MPNN + C 组五个描述符。

依赖 PyTorch、RDKit、NumPy 和 scikit-learn。使用 CPU，固定训练轮数，
仅在每个模型训练结束后评估 validation.csv。
"""

import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from typing import NamedTuple

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader

from train_c_tune_alpha import DESCRIPTORS


ROOT = Path(__file__).resolve().parent
SEEDS = (11, 23, 37, 53, 71)
HIDDEN = 64
DEPTH = 3
EPOCHS = 40
BATCH_SIZE = 32
LR = 0.001
RIDGE_RMSE = 0.8628850243857686
ELEMENTS = (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53)
BOND_TYPES = ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC")
BOND_WIDTH = len(BOND_TYPES) + 1 + 2 + 3


class Graph(NamedTuple):
    atoms: torch.Tensor
    bonds: torch.Tensor
    source: torch.Tensor
    target: torch.Tensor


def encode_graph(mol):
    atoms = []
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        chiral = atom.GetChiralTag()
        atoms.append([
            *(z == element for element in ELEMENTS), z not in ELEMENTS,
            atom.GetTotalDegree() / 4, atom.GetFormalCharge(),
            atom.GetTotalNumHs() / 4, atom.GetIsAromatic(), atom.IsInRing(),
            chiral == Chem.ChiralType.CHI_TETRAHEDRAL_CW,
            chiral == Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
        ])

    bonds, source, target = [], [], []
    for bond in mol.GetBonds():
        kind = str(bond.GetBondType())
        stereo = bond.GetStereo()
        features = [
            *(kind == value for value in BOND_TYPES), kind not in BOND_TYPES,
            bond.GetIsConjugated(), bond.IsInRing(),
            stereo == Chem.BondStereo.STEREOE, stereo == Chem.BondStereo.STEREOZ,
            stereo == Chem.BondStereo.STEREOANY,
        ]
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        # 正向和反向边总是相邻，批处理后也可用边索引异或 1 找到反向边。
        bonds.extend((features, features))
        source.extend((i, j))
        target.extend((j, i))
    return Graph(torch.tensor(atoms, dtype=torch.float32),
                 torch.tensor(bonds, dtype=torch.float32).reshape(-1, BOND_WIDTH),
                 torch.tensor(source, dtype=torch.long), torch.tensor(target, dtype=torch.long))


def load_split(split):
    functions = [getattr(Descriptors, name) for name in DESCRIPTORS]
    graphs, descriptors, labels = [], [], []
    with (ROOT / "prepared" / f"{split}.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            mol = Chem.MolFromSmiles(row["smiles"])
            if mol is None or mol.GetNumAtoms() == 0:
                raise ValueError(f"{split} 分子无法解析：{row['CMPD_CHEMBLID']}")
            values = [function(mol) for function in functions]
            label = float(row["exp"])
            if not np.isfinite([*values, label]).all():
                raise ValueError(f"{split} 描述符或标签非有限：{row['CMPD_CHEMBLID']}")
            graphs.append(encode_graph(mol))
            descriptors.append(values)
            labels.append(label)
    return graphs, descriptors, torch.tensor(labels, dtype=torch.float32)


def collate(samples):
    graphs, descriptors, labels = zip(*samples)
    source, target, membership = [], [], []
    offset = 0
    for i, graph in enumerate(graphs):
        n_atoms = len(graph.atoms)
        source.append(graph.source + offset)
        target.append(graph.target + offset)
        membership.append(torch.full((n_atoms,), i, dtype=torch.long))
        offset += n_atoms
    graph = Graph(torch.cat([g.atoms for g in graphs]), torch.cat([g.bonds for g in graphs]),
                  torch.cat(source), torch.cat(target))
    return graph, torch.cat(membership), torch.stack(descriptors), torch.stack(labels)


class DMPNN(nn.Module):
    def __init__(self, atom_width, use_descriptors):
        super().__init__()
        self.use_descriptors = use_descriptors
        self.edge_input = nn.Linear(atom_width + BOND_WIDTH, HIDDEN)
        self.edge_update = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.atom_output = nn.Linear(atom_width + HIDDEN, HIDDEN)
        readout_width = HIDDEN + (len(DESCRIPTORS) if use_descriptors else 0)
        self.readout = nn.Sequential(nn.Linear(readout_width, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))

    def forward(self, graph, membership, descriptors):
        atoms, bonds, source, target = graph
        initial = self.edge_input(torch.cat((atoms[source], bonds), dim=1)).relu()
        messages = initial
        reverse = torch.arange(len(source), device=source.device) ^ 1
        for _ in range(DEPTH - 1):
            incoming = messages.new_zeros((len(atoms), HIDDEN)).index_add_(0, target, messages)
            # u→v 只接收进入 u 且不来自 v 的消息。
            neighbors = incoming[source] - messages[reverse]
            messages = (initial + self.edge_update(neighbors)).relu()
        incoming = messages.new_zeros((len(atoms), HIDDEN)).index_add_(0, target, messages)
        atom_states = self.atom_output(torch.cat((atoms, incoming), dim=1)).relu()
        pooled = atom_states.new_zeros((len(descriptors), HIDDEN)).index_add_(0, membership, atom_states)
        pooled = pooled / membership.bincount().unsqueeze(1)
        if self.use_descriptors:
            pooled = torch.cat((pooled, descriptors), dim=1)
        return self.readout(pooled).squeeze(1)


def train_and_score(train, validation_loader, seed, use_descriptors):
    torch.manual_seed(seed)
    # 独立控制批次顺序，同一种子下两组的每轮训练样本顺序完全相同。
    order = torch.Generator().manual_seed(seed)
    loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, generator=order, collate_fn=collate)
    model = DMPNN(train[0][0].atoms.shape[1], use_descriptors)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(EPOCHS):
        for graph, membership, desc, label in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(graph, membership, desc), label)
            loss.backward()
            optimizer.step()

    model.eval()
    errors = []
    with torch.no_grad():
        for graph, membership, desc, label in validation_loader:
            errors.append(model(graph, membership, desc).double() - label.double())
    errors = torch.cat(errors)
    return {"rmse": errors.square().mean().sqrt().item(), "mae": errors.abs().mean().item()}


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    train_graphs, train_desc, train_y = load_split("train")
    val_graphs, val_desc, val_y = load_split("validation")
    scaler = StandardScaler()
    train_x = torch.tensor(scaler.fit_transform(train_desc), dtype=torch.float32)
    val_x = torch.tensor(scaler.transform(val_desc), dtype=torch.float32)
    train = list(zip(train_graphs, train_x, train_y))
    validation = list(zip(val_graphs, val_x, val_y))
    val_loader = DataLoader(validation, batch_size=BATCH_SIZE, collate_fn=collate)

    output = ROOT / "experiments" / "G_dmpnn" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    variants = {"graph_only": False, "graph_plus_descriptors": True}
    scores = {name: [] for name in variants}
    with (output / "seed_scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "model", "validation_rmse", "validation_mae"])
        for seed in SEEDS:
            for name, use_descriptors in variants.items():
                print(f"G 组 | seed={seed} | {name} | 开始训练", flush=True)
                metrics = train_and_score(train, val_loader, seed, use_descriptors)
                scores[name].append(metrics["rmse"])
                writer.writerow([seed, name, metrics["rmse"], metrics["mae"]])
                file.flush()
                print(f"验证 RMSE={metrics['rmse']:.5f} | MAE={metrics['mae']:.5f}", flush=True)

    report = {
        "seeds": SEEDS, "epochs": EPOCHS, "hidden": HIDDEN, "depth": DEPTH,
        "batch_size": BATCH_SIZE, "learning_rate": LR, "descriptors": DESCRIPTORS,
        "n_train": len(train), "n_validation": len(validation), "ridge_rmse": RIDGE_RMSE,
        "models": {},
    }
    for name, values in scores.items():
        avg, sd = mean(values), stdev(values)
        report["models"][name] = {"mean_rmse": avg, "sample_sd_rmse": sd, "gain_vs_ridge": RIDGE_RMSE - avg}
        print(f"{name} | 验证 RMSE 均值 ± 样本标准差 = {avg:.5f} ± {sd:.5f} | "
              f"Ridge − 均值 = {RIDGE_RMSE - avg:+.5f}")
    gains = [a - b for a, b in zip(scores["graph_only"], scores["graph_plus_descriptors"])]
    report["paired_descriptor_gain"] = {"mean": mean(gains), "sample_sd": stdev(gains)}
    print(f"同种子配对 RMSE 降幅（仅图 − 图加描述符）= {mean(gains):+.5f} ± {stdev(gains):.5f}")
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"G 组结果已保存至 {output}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-env"]:
        print(f"G 环境检查通过 | Python={sys.executable} | PyTorch={torch.__version__}")
    elif sys.argv[1:]:
        sys.exit("可选参数：--check-env（仅检查环境）")
    else:
        main()
