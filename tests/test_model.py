import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data_prep import FEATURES
from train_model import baseline_predictions, metrics, model_input, nonnegative, predict_saved


class ModelTests(unittest.TestCase):
    def test_feature_order_and_input(self):
        frame = pd.DataFrame({name: [index] for index, name in enumerate(reversed(FEATURES))})
        selected = model_input(frame, FEATURES)
        self.assertEqual(list(selected), FEATURES)
        self.assertEqual(selected.iloc[0].tolist(), list(reversed(range(len(FEATURES)))))
        with self.assertRaises(ValueError):
            model_input(frame, ["household_ID"])

    def test_baselines_and_nonnegative_policy(self):
        frame = pd.DataFrame({"lag_1": [0, 12], "previous_3_mean": [4, 10]})
        result = baseline_predictions(frame)
        np.testing.assert_array_equal(result["persistence"], [0, 12])
        np.testing.assert_array_equal(result["three_month_average"], [4, 10])
        np.testing.assert_array_equal(nonnegative([-3, 2]), [0, 2])
        with self.assertRaises(ValueError):
            nonnegative([float("nan")])

    def test_metric_values(self):
        score = metrics([0, 2], [0, 0], persistence_mae=2)
        self.assertAlmostEqual(score["mae"], 1)
        self.assertAlmostEqual(score["rmse"], np.sqrt(2))
        self.assertAlmostEqual(score["r2"], -1)
        self.assertAlmostEqual(score["mae_improvement_vs_persistence_pct"], 50)

    def test_saved_model_predicts_without_training(self):
        root = Path(__file__).resolve().parents[1]
        model_path = root / "models/catboost_model.cbm"
        metadata_path = root / "models/model_metadata.json"
        self.assertTrue(model_path.is_file())
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        features = meta["model_features"]
        payload = {name: 100.0 for name in features}
        payload.update({"previous_3_std": 0.0, "change_1_2": 0.0,
                        "change_2_3": 0.0, "target_month_number": 6.0,
                        "target_quarter": 2.0, "target_year": 2024.0})
        value = predict_saved(model_path, metadata_path, payload)
        self.assertTrue(np.isfinite(value))
        self.assertGreaterEqual(value, 0)
        with self.assertRaises(ValueError):
            predict_saved(model_path, metadata_path, {"lag_1": 1})


if __name__ == "__main__":
    unittest.main()
