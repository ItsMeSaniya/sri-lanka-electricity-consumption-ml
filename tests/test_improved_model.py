import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data_prep import make_prediction_rows
from improve_model import FOLDS, SIX_FEATURES, load_saved, make_six_month_rows, reconstruct


class ImprovementTests(unittest.TestCase):
    def sample(self, target=7.0):
        months = pd.period_range("2022-10", periods=7, freq="M")
        return pd.DataFrame({"household_ID": ["A"] * 7, "month": months,
                             "consumption": [1., 2., 3., 4., 5., 6., target]})

    def test_six_month_features_and_no_future_leakage(self):
        first = make_six_month_rows(self.sample(7.0))
        second = make_six_month_rows(self.sample(700.0))
        self.assertEqual(len(first), 1)
        self.assertEqual(first[SIX_FEATURES].iloc[0].tolist(), second[SIX_FEATURES].iloc[0].tolist())
        self.assertEqual(first.lag_1.iloc[0], 6)
        self.assertEqual(first.lag_6.iloc[0], 1)
        self.assertEqual(first.previous_6_mean.iloc[0], 3.5)
        self.assertEqual(first.recent_vs_earlier_mean.iloc[0], 3)
        self.assertEqual(make_prediction_rows(self.sample()).lag_3.iloc[-1], 4)

    def test_missing_zero_and_nonconsecutive_history(self):
        clean = self.sample()
        clean.loc[0, "consumption"] = 0
        self.assertEqual(len(make_six_month_rows(clean)), 1)
        clean.loc[1, "consumption"] = np.nan
        self.assertTrue(make_six_month_rows(clean).empty)
        clean = self.sample().drop(index=1)
        self.assertTrue(make_six_month_rows(clean).empty)

    def test_fold_boundaries(self):
        expected = [("2023-06", "2023-07"), ("2023-09", "2023-10"),
                    ("2023-12", "2024-01")]
        self.assertEqual([(fold[2], fold[3]) for fold in FOLDS], expected)
        self.assertEqual(FOLDS[-1][4], "2024-04")

    def test_residual_weights_and_nonnegative_output(self):
        np.testing.assert_allclose(reconstruct([10, 0], [4, -4], "residual", .25), [11, 0])
        np.testing.assert_allclose(reconstruct([10], [-20], "residual", 1), [0])
        np.testing.assert_allclose(reconstruct([10], [-1], "direct"), [0])
        with self.assertRaises(ValueError):
            reconstruct([1], [np.nan], "residual")

    def test_saved_model_loads_without_retraining(self):
        root = Path(__file__).resolve().parents[1]
        metadata_path = root / "models/improved_model_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        values = {name: 100.0 for name in metadata["features"]}
        fixture = {"target_month_number": 6.0, "target_quarter": 2.0,
                   "target_year": 2024.0, "previous_3_std": 0.0,
                   "previous_6_std": 0.0, "change_1_2": 0.0,
                   "change_2_3": 0.0, "recent_vs_earlier_mean": 0.0}
        values.update({key: value for key, value in fixture.items() if key in values})
        value = load_saved(root / "models/improved_catboost.cbm", metadata_path, values)
        self.assertTrue(np.isfinite(value))
        self.assertGreaterEqual(value, 0)


if __name__ == "__main__":
    unittest.main()
