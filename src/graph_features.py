"""Deterministic Weisfeiler-Lehman graph-hash features.

The implementation is a lightweight feature-engineering analogue of the
iterative neighborhood refinement used by graph kernels and message-passing
models. It does not train a neural message-passing network.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

WL_RADIUS = 3
WL_BITS = 2048


def _stable_hash(text: str, digest_size: int = 8) -> str:
    return hashlib.blake2b(
        text.encode("utf-8"),
        digest_size=digest_size,
    ).hexdigest()


def _bit_index(text: str, n_bits: int) -> int:
    digest = hashlib.blake2b(
        text.encode("utf-8"),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, byteorder="big") % n_bits


def _initial_atom_label(atom: Chem.Atom) -> str:
    return "|".join(
        [
            f"Z{atom.GetAtomicNum()}",
            f"D{atom.GetDegree()}",
            f"Q{atom.GetFormalCharge()}",
            f"H{atom.GetTotalNumHs()}",
            f"A{int(atom.GetIsAromatic())}",
            f"X{int(atom.GetHybridization())}",
            f"R{int(atom.IsInRing())}",
        ]
    )


def wl_graph_fingerprint(
    smiles: str,
    *,
    radius: int = WL_RADIUS,
    n_bits: int = WL_BITS,
) -> np.ndarray:
    """Return one deterministic WL-style graph fingerprint."""

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles}")

    molecule = Chem.AddHs(molecule)
    labels = [_initial_atom_label(atom) for atom in molecule.GetAtoms()]
    values = np.zeros(n_bits, dtype=np.float32)

    for iteration in range(radius + 1):
        for label in labels:
            values[
                _bit_index(f"r{iteration}:{label}", n_bits)
            ] = 1.0

        if iteration == radius:
            break

        new_labels: list[str] = []
        for atom in molecule.GetAtoms():
            neighbors: list[str] = []
            for bond in atom.GetBonds():
                other = (
                    bond.GetEndAtom()
                    if bond.GetBeginAtomIdx() == atom.GetIdx()
                    else bond.GetBeginAtom()
                )
                neighbors.append(
                    f"{int(bond.GetBondType())}:{labels[other.GetIdx()]}"
                )
            neighbors.sort()
            signature = labels[atom.GetIdx()] + "|" + "/".join(neighbors)
            new_labels.append(_stable_hash(signature))
        labels = new_labels

    return values


def wl_graph_fingerprints(
    smiles_values: Sequence[str],
    *,
    radius: int = WL_RADIUS,
    n_bits: int = WL_BITS,
) -> np.ndarray:
    rows = [
        wl_graph_fingerprint(
            smiles,
            radius=radius,
            n_bits=n_bits,
        )
        for smiles in smiles_values
    ]
    return np.asarray(rows, dtype=np.float32)
