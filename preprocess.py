"""Prepare the project's Lipophilicity.csv with RDKit."""

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold


ROOT = Path(__file__).resolve().parent
FIELDS = ("CMPD_CHEMBLID", "exp", "smiles")


def clean(output):
    candidates = []
    decisions = {}
    first_line = {}
    labels = defaultdict(set)
    with (ROOT / "Lipophilicity.csv").open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not set(FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError(f"Expected columns: {FIELDS}")
        for line, row in enumerate(reader, 2):
            target = (row["exp"] or "").strip()
            smiles = (row["smiles"] or "").strip()
            record = tuple(row[k] for k in FIELDS)
            if record in first_line:
                decisions[line] = (row, "excluded", f"exact duplicate of line {first_line[record]}")
                continue
            first_line[record] = line
            problems = [f"missing {k}" for k in FIELDS if not (row[k] or "").strip()]
            try:
                value = float(target)
            except ValueError:
                value = math.nan
            if target and not math.isfinite(value):
                problems.append("invalid exp")
            mol = Chem.MolFromSmiles(smiles) if smiles else None
            if smiles and (mol is None or not mol.GetNumAtoms()):
                problems.append("invalid structure")
            if problems:
                decisions[line] = (row, "excluded", ", ".join(problems))
                continue
            key = Chem.MolToSmiles(mol, isomericSmiles=True)
            candidates.append((line, row, mol, key))
            labels[key].add(value)

    rows, molecules = [], []
    for line, row, mol, key in candidates:
        if len(labels[key]) > 1:
            decisions[line] = (row, "excluded", f"conflicting exp values: {sorted(labels[key])}")
            continue
        if row["CMPD_CHEMBLID"] in {"CHEMBL_HUGE_1", "CHEMBL_HUGE_2"}:
            decisions[line] = (row, "retained", "reviewed long, parseable SMILES")
        rows.append(row)
        molecules.append(mol)

    with (output / "cleaning_log.csv").open("w", newline="", encoding="utf-8") as report:
        writer = csv.writer(report)
        writer.writerow(["csv_line", *FIELDS, "decision", "reason"])
        for line, (row, decision, reason) in sorted(decisions.items()):
            writer.writerow([line, *(row[k] for k in FIELDS), decision, reason])
    if not rows:
        raise ValueError("No usable molecules")
    return rows, molecules


def prepare():
    output = ROOT / "prepared"
    output.mkdir(exist_ok=True)
    rows, molecules = clean(output)
    groups = defaultdict(list)
    scaffolds = []
    for i, mol in enumerate(molecules):
        # Acyclic structures have an empty Murcko scaffold, regardless of chain length.
        key = ""
        if mol.GetRingInfo().NumRings():
            key = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        scaffolds.append(key)
        groups[key].append(i)

    # Keep whole scaffold groups together, including the empty acyclic scaffold.
    splits = {"train": [], "validation": [], "test": []}
    train_limit = round(len(rows) * 0.8)
    valid_limit = round(len(rows) * 0.1)
    for _, members in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
        if len(splits["train"]) + len(members) <= train_limit:
            split = "train"
        elif len(splits["validation"]) + len(members) <= valid_limit:
            split = "validation"
        else:
            split = "test"
        splits[split].extend(members)

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True
    )
    for split, indices in splits.items():
        indices.sort()
        with (output / f"{split}.csv").open("w", newline="", encoding="utf-8") as dest:
            writer = csv.DictWriter(dest, fieldnames=[*FIELDS, "scaffold"])
            writer.writeheader()
            for i in indices:
                writer.writerow({**rows[i], "scaffold": scaffolds[i]})
        X = np.array([generator.GetFingerprintAsNumPy(molecules[i]) for i in indices],
                     dtype=np.uint8).reshape(-1, 2048)
        np.savez_compressed(output / f"{split}.npz", X=X,
                            y=np.array([float(rows[i]["exp"]) for i in indices]),
                            CMPD_CHEMBLID=np.array([rows[i]["CMPD_CHEMBLID"] for i in indices]))
        print(split, len(indices), "molecules,", len({scaffolds[i] for i in indices}), "scaffolds")


if __name__ == "__main__":
    prepare()
