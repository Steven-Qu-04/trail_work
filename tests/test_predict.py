"""Smoke tests for the external prediction interface."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.predict import run_prediction


class PredictSmokeTest(unittest.TestCase):
    def test_prediction_interface_handles_partial_invalid_input(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        rows = pd.DataFrame(
            [
                ("CHEMBL1", "1.0", "CCO"),
                ("CHEMBL2", "", "c1ccccc1"),
                ("CHEMBL3", "2.0", "C1("),
            ],
            columns=["CMPD_CHEMBLID", "exp", "smiles"],
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "input.csv"
            rows.to_csv(input_path, index=False)
            summary = run_prediction(
                input_path,
                project_root / "models" / "phase4_best.joblib",
                root / "predictions.csv",
                root / "report.json",
                root / "report.md",
            )
            predictions = pd.read_csv(root / "predictions.csv")

        self.assertEqual(summary["prediction_counts"]["rows"], 3)
        self.assertEqual(summary["prediction_counts"]["predicted"], 2)
        self.assertEqual(summary["prediction_counts"]["invalid_smiles"], 1)
        self.assertEqual(
            predictions.loc[
                predictions["CMPD_CHEMBLID"].eq("CHEMBL3"), "status"
            ].item(),
            "invalid_smiles",
        )


if __name__ == "__main__":
    unittest.main()
