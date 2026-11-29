"""C 组：在 B 组的 Morgan 指纹和 MolLogP 后加入四个整体性质。"""

from ridge_experiment import run_experiment


if __name__ == "__main__":
    run_experiment(
        group="C",
        descriptor_names=("MolLogP", "MolWt", "TPSA", "NumHDonors", "NumHAcceptors"),
        reference_group="B",
        reference_descriptor_count=1,
    )
