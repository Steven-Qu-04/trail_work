"""训练交付用的 I 组模型，默认种子取原实验顺序中的第一个（11）。"""

import argparse
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
from rdkit import Chem
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import torch

from train_c_tune_alpha import DESCRIPTORS
from train_d_ionizable import ACID_RULES, BASIC_RULES, count_centers
from train_g_dmpnn import HIDDEN, DEPTH
from train_i_ensemble import F_C, F_GAMMA, ROOT, fit_graph_model, read_inputs

DEFAULT_MODEL = ROOT / "models" / "ensemble.joblib"


def train(path):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    rules = ACID_RULES | BASIC_RULES
    counters = [partial(count_centers, query=Chem.MolFromSmarts(s)) for s in rules.values()]
    fp, desc, labels, _, samples = read_inputs("train", counters)
    scaler = StandardScaler()
    svr = SVR(kernel="rbf", C=F_C, gamma=F_GAMMA, epsilon=0.1)
    svr.fit(np.column_stack((fp, scaler.fit_transform(desc))), labels)
    print("SVR 完成，开始训练 seed=11 的仅图模型。", flush=True)
    graph = fit_graph_model(samples, 11)
    bundle = {
        "format": 1, "seed": 11, "F_weight": 0.5, "svr": svr, "scaler": scaler,
        "descriptors": DESCRIPTORS, "rules": rules,
        "fingerprint": {"radius": 2, "fpSize": 2048, "includeChirality": True},
        "atom_width": samples[0][0].atoms.shape[1], "hidden": HIDDEN, "depth": DEPTH,
        "graph_state": {k: v.detach().cpu().numpy() for k, v in graph.state_dict().items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        joblib.dump(bundle, tmp_path, compress=3)
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)
    print(f"模型已保存到 {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    train(parser.parse_args().model)
