"""Smoke tests for phase-one data auditing."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.preprocess import run_preprocessing


class PreprocessSmokeTest(unittest.TestCase):
    def test_audit_deduplication_and_conflict_handling(self) -> None:
        rows = [
            ("CHEMBL1", "1.0", "CCO"),
            ("CHEMBL2", "1.00", "OCC"),
            ("CHEMBL3", "2.0", "CCC"),
            ("CHEMBL4", "3.0", "CCN"),
            ("CHEMBL5", "4.0", "CCN"),
            ("CHEMBL6", "999999", "CCCl"),
            ("CHEMBL_BAD", "not_a_number", "CCBr"),
            ("CHEMBL8", "1.2", "C1("),
            ("CHEMBL9", "1.5", "C" * 513),
            ("CHEMBL10", "", "CCF"),
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "input.csv"
            output_dir = root / "outputs"
            pd.DataFrame(rows, columns=["CMPD_CHEMBLID", "exp", "smiles"]).to_csv(
                input_path, index=False
            )

            summary = run_preprocessing(input_path, output_dir)
            cleaned = pd.read_csv(output_dir / "cleaned.csv")
            audit = pd.read_csv(output_dir / "record_audit.csv")
            report = json.loads(
                (output_dir / "data_audit.json").read_text(encoding="utf-8")
            )

        self.assertEqual(list(cleaned.columns), ["CMPD_CHEMBLID", "exp", "smiles"])
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned["smiles"].nunique(), 2)
        self.assertEqual(summary["duplicates"]["canonical_conflict_groups"], 1)
        self.assertEqual(summary["duplicates"]["canonical_conflict_rows"], 2)
        self.assertTrue(
            audit["reject_reasons"]
            .fillna("")
            .str.contains("smiles_too_long")
            .any()
        )
        self.assertEqual(report["pipeline"]["input_rows"], len(rows))


if __name__ == "__main__":
    unittest.main()
