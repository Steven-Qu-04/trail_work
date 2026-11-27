"""Tests for reproducible scaffold-based data splitting."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.split import create_scaffold_split


class ScaffoldSplitTest(unittest.TestCase):
    def test_groups_do_not_cross_splits_and_result_is_reproducible(self) -> None:
        frame = pd.DataFrame(
            [
                ("CHEMBL1", 1.0, "c1ccccc1"),
                ("CHEMBL2", 1.2, "Oc1ccccc1"),
                ("CHEMBL3", 2.0, "c1ccncc1"),
                ("CHEMBL4", 2.2, "Oc1ccncc1"),
                ("CHEMBL5", 3.0, "CCO"),
                ("CHEMBL6", 3.2, "CCN"),
                ("CHEMBL7", 3.4, "CCC"),
                ("CHEMBL8", 3.6, "CCCl"),
                ("CHEMBL9", 3.8, "CCBr"),
                ("CHEMBL10", 4.0, "CCF"),
            ],
            columns=["CMPD_CHEMBLID", "exp", "smiles"],
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "cleaned.csv"
            frame.to_csv(input_path, index=False)
            first_summary = create_scaffold_split(
                input_path,
                root / "first",
                seed=17,
                train_fraction=0.5,
                valid_fraction=0.25,
            )
            second_summary = create_scaffold_split(
                input_path,
                root / "second",
                seed=17,
                train_fraction=0.5,
                valid_fraction=0.25,
            )
            first_assignments = pd.read_csv(root / "first" / "split_assignments.csv")
            second_assignments = pd.read_csv(root / "second" / "split_assignments.csv")

        pd.testing.assert_frame_equal(first_assignments, second_assignments)
        self.assertEqual(
            first_summary["splits"], second_summary["splits"]
        )
        self.assertTrue(first_summary["checks"]["no_scaffold_leakage"])
        self.assertTrue(first_summary["checks"]["row_count_matches"])
        group_splits = first_assignments.groupby("scaffold_group_key")["split"].nunique()
        self.assertTrue((group_splits == 1).all())


if __name__ == "__main__":
    unittest.main()
