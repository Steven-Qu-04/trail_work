"""Molecular feature extraction for Lipophilicity models."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

MORGAN_RADIUS = 2
MORGAN_BITS = 2048

DESCRIPTOR_FUNCTIONS = {
    "MolWt": Descriptors.MolWt,
    "MolLogP": Descriptors.MolLogP,
    "NumHDonors": Descriptors.NumHDonors,
    "NumHAcceptors": Descriptors.NumHAcceptors,
    "NumRotatableBonds": Descriptors.NumRotatableBonds,
    "TPSA": Descriptors.TPSA,
    "RingCount": rdMolDescriptors.CalcNumRings,
    "NumAromaticRings": rdMolDescriptors.CalcNumAromaticRings,
    "NumAliphaticRings": rdMolDescriptors.CalcNumAliphaticRings,
    "NumSaturatedRings": rdMolDescriptors.CalcNumSaturatedRings,
    "FractionCSP3": rdMolDescriptors.CalcFractionCSP3,
    "HeavyAtomCount": Descriptors.HeavyAtomCount,
    "NumHeteroatoms": rdMolDescriptors.CalcNumHeteroatoms,
    "LabuteASA": Descriptors.LabuteASA,
    "BertzCT": Descriptors.BertzCT,
    "Chi0": Descriptors.Chi0,
    "Chi1": Descriptors.Chi1,
    "Kappa1": Descriptors.Kappa1,
    "Kappa2": Descriptors.Kappa2,
    "Kappa3": Descriptors.Kappa3,
    "NumRadicalElectrons": Descriptors.NumRadicalElectrons,
    "MaxPartialCharge": Descriptors.MaxPartialCharge,
    "MinPartialCharge": Descriptors.MinPartialCharge,
    "MaxAbsPartialCharge": Descriptors.MaxAbsPartialCharge,
    "MinAbsPartialCharge": Descriptors.MinAbsPartialCharge,
}
DESCRIPTOR_NAMES = tuple(DESCRIPTOR_FUNCTIONS)


def _molecule_from_smiles(smiles: str) -> Chem.Mol:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles}")
    return molecule


def morgan_fingerprints(
    smiles_values: Sequence[str],
    *,
    radius: int = MORGAN_RADIUS,
    n_bits: int = MORGAN_BITS,
) -> np.ndarray:
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius,
        fpSize=n_bits,
    )
    rows = [
        generator.GetFingerprintAsNumPy(_molecule_from_smiles(smiles))
        for smiles in smiles_values
    ]
    return np.asarray(rows, dtype=np.float32)


def rdkit_descriptors(smiles_values: Sequence[str]) -> np.ndarray:
    rows: list[list[float]] = []
    for smiles in smiles_values:
        molecule = _molecule_from_smiles(smiles)
        rows.append(
            [float(function(molecule)) for function in DESCRIPTOR_FUNCTIONS.values()]
        )
    values = np.asarray(rows, dtype=np.float64)
    values[~np.isfinite(values)] = np.nan
    return values


def build_feature_matrices(
    smiles_values: Sequence[str],
) -> dict[str, np.ndarray]:
    fingerprints = morgan_fingerprints(smiles_values)
    descriptors = rdkit_descriptors(smiles_values)
    return {
        "morgan": fingerprints,
        "descriptors": descriptors,
        "combined": np.hstack([fingerprints, descriptors]),
    }


def feature_manifest() -> dict[str, object]:
    return {
        "morgan_radius": MORGAN_RADIUS,
        "morgan_bits": MORGAN_BITS,
        "descriptor_names": list(DESCRIPTOR_NAMES),
        "descriptor_count": len(DESCRIPTOR_NAMES),
    }
