"""B 组：在 A 组的 2048 位 Morgan 指纹后加入 MolLogP。"""

from ridge_experiment import run_experiment


if __name__ == "__main__":
    run_experiment(
        group="B",
        descriptor_names=("MolLogP",),
        reference_group="A",
        reference_descriptor_count=0,
    )
