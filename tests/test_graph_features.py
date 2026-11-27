"""Tests for deterministic WL graph-hash features."""

from __future__ import annotations

import unittest

import numpy as np

from src.graph_features import WL_BITS, wl_graph_fingerprints


class GraphFeatureTest(unittest.TestCase):
    def test_shape_finiteness_and_equivalent_smiles(self) -> None:
        values = wl_graph_fingerprints(["CCO", "OCC", "c1ccccc1"])
        self.assertEqual(values.shape, (3, WL_BITS))
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue(np.array_equal(values[0], values[1]))
        self.assertGreater(int(values[0].sum()), 0)
        self.assertGreater(int(values[2].sum()), 0)


if __name__ == "__main__":
    unittest.main()
