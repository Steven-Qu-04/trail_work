"""Verify that the independent audit fails after deliberate data corruption."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    source_phase2 = project_root / "outputs" / "phase2"

    with tempfile.TemporaryDirectory() as temporary_directory:
        temporary_root = Path(temporary_directory)
        corrupted_phase2 = temporary_root / "phase2"
        shutil.copytree(source_phase2, corrupted_phase2)

        valid_path = corrupted_phase2 / "valid.csv"
        valid = pd.read_csv(valid_path)
        valid.iloc[:-1].to_csv(valid_path, index=False)

        command = [
            sys.executable,
            str(project_root / "qa" / "verify_phases_1_2.py"),
            "--phase1-dir",
            str(project_root / "outputs" / "phase1"),
            "--phase2-dir",
            str(corrupted_phase2),
            "--output-dir",
            str(temporary_root / "qa"),
        ]
        completed = subprocess.run(
            command,
            cwd=project_root,
            text=True,
            capture_output=True,
            check=False,
        )

    if completed.returncode == 0:
        raise SystemExit(
            "Negative-control failed: corrupted split data was incorrectly accepted.\n"
            + completed.stdout
            + completed.stderr
        )
    if "FAILED" not in completed.stdout:
        raise SystemExit(
            "Negative-control failed for an unexpected reason.\n"
            + completed.stdout
            + completed.stderr
        )
    print("Negative control passed: deliberate corruption was detected.")
    print("Detected checks:")
    for line in completed.stdout.splitlines():
        if line.startswith("FAILED"):
            print(line)


if __name__ == "__main__":
    main()
