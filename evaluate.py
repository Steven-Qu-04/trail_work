"""从带 CMPD_CHEMBLID、smiles、exp 的 CSV 生成逐行预测与检验报告。"""

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import torch

from train_d_ionizable import count_centers
from train_final import DEFAULT_MODEL
from train_g_dmpnn import BATCH_SIZE, DEPTH, HIDDEN, DMPNN, collate, encode_graph


def evaluate(input_path, model_path, output):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    bundle = joblib.load(model_path)
    if (bundle["format"], bundle["depth"], bundle["hidden"]) != (1, DEPTH, HIDDEN):
        raise ValueError("模型格式或网络结构不匹配")
    graph = DMPNN(bundle["atom_width"], use_descriptors=False)
    graph.load_state_dict({k: torch.from_numpy(v) for k, v in bundle["graph_state"].items()})
    graph.eval()
    generator = rdFingerprintGenerator.GetMorganGenerator(**bundle["fingerprint"])
    descriptors = [getattr(Descriptors, name) for name in bundle["descriptors"]]
    queries = [Chem.MolFromSmarts(s) for s in bundle["rules"].values()]
    scores_y, scores_pred = [], []
    predicted = 0
    with input_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"CMPD_CHEMBLID", "smiles", "exp"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV 缺少列：{sorted(required.difference(reader.fieldnames or []))}")
        records = []
        for index, row in enumerate(reader, start=1):
            records.append({"row": index, **{k: row[k] for k in required},
                            "F": "", "G": "", "prediction": "", "status": ""})

    for start in range(0, len(records), BATCH_SIZE):
        valid, fps, features, graphs = [], [], [], []
        for record in records[start:start + BATCH_SIZE]:
            smiles = (record["smiles"] or "").strip()
            mol = Chem.MolFromSmiles(smiles) if smiles else None
            if mol is None or not mol.GetNumAtoms():
                record["status"] = "invalid_smiles"
                continue
            values = [f(mol) for f in descriptors] + [count_centers(mol, query=q) for q in queries]
            if not np.isfinite(values).all():
                record["status"] = "invalid_features"
                continue
            valid.append(record)
            fps.append(generator.GetFingerprintAsNumPy(mol))
            features.append(values)
            graphs.append((encode_graph(mol), torch.empty(0), torch.tensor(0.0)))
        if not valid:
            continue
        pred_f = bundle["svr"].predict(np.column_stack((fps, bundle["scaler"].transform(features))))
        inputs, membership, empty, _ = collate(graphs)
        with torch.no_grad():
            pred_g = graph(inputs, membership, empty).double().numpy()
        for record, f, g in zip(valid, pred_f, pred_g, strict=True):
            w = bundle["F_weight"]
            prediction = float(w * f + (1 - w) * g)
            record.update(F=float(f), G=float(g), prediction=prediction, status="ok")
            predicted += 1
            try:
                actual = float(record["exp"])
            except (ValueError, TypeError):
                actual = math.nan
            if math.isfinite(actual):
                scores_y.append(actual)
                scores_pred.append(prediction)
            else:
                record["status"] = "invalid_label"
    report = {"input": input_path.name, "seed": bundle["seed"], "rows": len(records),
              "predicted": predicted, "scored": len(scores_y),
              "rmse": float(root_mean_squared_error(scores_y, scores_pred)) if scores_y else None,
              "mae": float(mean_absolute_error(scores_y, scores_pred)) if scores_y else None}
    output.mkdir(parents=True, exist_ok=False)
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["row", "CMPD_CHEMBLID", "smiles", "exp",
                                                 "F", "G", "prediction", "status"])
        writer.writeheader()
        writer.writerows(records)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{output} | {report}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("test.csv"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, help="新建报告目录，默认按时间命名")
    args = parser.parse_args()
    destination = args.output or Path("reports") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    evaluate(args.input, args.model, destination)
