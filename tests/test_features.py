"""Tests for molecular features and regression metrics."""

from __future__ import annotations

import math
import unittest

import numpy as np

from src.features import (
    DESCRIPTOR_NAMES,
    MORGAN_BITS,
    build_feature_matrices,
)
from src.train import regression_metrics


class FeatureAndMetricTest(unittest.TestCase):
    def test_feature_shapes_and_finite_values(self) -> None:
        features = build_feature_matrices(["CCO", "c1ccccc1"])
        self.assertEqual(features["morgan"].shape, (2, MORGAN_BITS))
        self.assertEqual(
            features["descriptors"].shape,
            (2, len(DESCRIPTOR_NAMES)),
        )
        self.assertEqual(
            features["combined"].shape,
            (2, MORGAN_BITS + len(DESCRIPTOR_NAMES)),
        )
        self.assertTrue(np.isfinite(features["morgan"]).all())
        self.assertTrue(np.isfinite(features["descriptors"]).all())

    def test_regression_metrics(self) -> None:
        metrics = regression_metrics(
            np.array([1.0, 2.0, 3.0]),
            np.array([1.0, 2.0, 4.0]),
        )
        self.assertTrue(math.isclose(metrics["rmse"], math.sqrt(1.0 / 3.0)))
        self.assertTrue(math.isclose(metrics["mae"], 1.0 / 3.0))
        self.assertAlmostEqual(metrics["r2"], 0.5)
        self.assertAlmostEqual(metrics["max_abs_error"], 1.0)


if __name__ == "__main__":
    unittest.main()
