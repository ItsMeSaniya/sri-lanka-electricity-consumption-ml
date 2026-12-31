import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from improve_model import SIX_FEATURES, load_saved, make_six_month_rows
from predict import build_features, load_model, predict


class PredictionTests(unittest.TestCase):
    def test_features_match_training_on_synthetic_history(self):
        readings = [1, 2, 3, 4, 5, 6]
        features, target = build_features(readings, "2023-03")
        months = pd.period_range("2022-10", periods=7, freq="M")
        source = pd.DataFrame({"household_ID": ["synthetic"] * 7, "month": months,
                               "consumption": readings + [999]})
        prepared = make_six_month_rows(source).iloc[0]
        self.assertEqual(str(target), "2023-04")
        self.assertEqual(list(features), SIX_FEATURES)
        np.testing.assert_allclose([features[name] for name in SIX_FEATURES],
                                   prepared[SIX_FEATURES].to_numpy(dtype=float))
        source.loc[6, "consumption"] = 10_000
        changed = make_six_month_rows(source).iloc[0]
        np.testing.assert_allclose(changed[SIX_FEATURES].to_numpy(dtype=float),
                                   prepared[SIX_FEATURES].to_numpy(dtype=float))

    def test_year_boundary_and_zero(self):
        features, target = build_features([0] * 6, "2024-12")
        self.assertEqual(str(target), "2025-01")
        self.assertEqual(features["target_quarter"], 1)
        self.assertEqual(features["previous_6_std"], 0)
        self.assertEqual(features["lag_1"], 0)

    def test_invalid_inputs(self):
        for readings in ([1] * 5, [1] * 7, [1, 2, 3, 4, 5, None],
                         [1, 2, 3, 4, 5, ""], [1, 2, 3, 4, 5, -1],
                         [1, 2, 3, 4, 5, float("nan")],
                         [1, 2, 3, 4, 5, float("inf")],
                         [1, 2, 3, 4, 5, "abc"]):
            with self.subTest(readings=readings), self.assertRaises(ValueError):
                build_features(readings, "2024-09")

    def test_saved_model_and_existing_inference_agree(self):
        root = Path(__file__).resolve().parents[1]
        model, metadata = load_model()
        readings = [80, 85, 90, 88, 94, 100]
        features, _ = build_features(readings, "2024-09")
        result = predict(readings, "2024-09", model, metadata)
        existing = load_saved(root / "models/improved_catboost.cbm",
                              root / "models/improved_model_metadata.json", features)
        self.assertAlmostEqual(result["estimate"], existing)
        self.assertEqual(result["persistence"], 100)
        self.assertAlmostEqual(result["difference"], result["estimate"] - 100)
        self.assertGreaterEqual(result["estimate"], 0)
        self.assertTrue(np.isfinite(result["estimate"]))


if __name__ == "__main__":
    unittest.main()
