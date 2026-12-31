import sys
import unittest
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from api import app
from predict import load_model, predict


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def request(self, month=10, year=2024, readings=None):
        return self.client.post("/api/predict", json={"target_month": month, "target_year": year,
                                                       "readings": readings if readings is not None else [80, 85, 90, 88, 94, 100]})

    def test_health_metrics_and_project_info(self):
        self.assertEqual(self.client.get("/api/health").json(), {"status": "ok"})
        scores = self.client.get("/api/metrics").json()
        self.assertEqual(scores["improvement"]["pooled_development"]["n"], 40112)
        self.assertEqual(self.client.get("/api/project-info").json()["raw_rows"], 101575)

    def test_saved_model_regression_and_historical_months(self):
        response = self.request()
        self.assertEqual(response.status_code, 200)
        data = response.json()
        model, metadata = load_model()
        expected = predict([80, 85, 90, 88, 94, 100], "2024-09", model, metadata)
        self.assertAlmostEqual(data["estimate"], expected["estimate"])
        self.assertAlmostEqual(data["estimate"], 94.01520382571279)
        self.assertEqual(data["persistence"], 100)
        self.assertEqual(data["historical_months"], ["2024-04", "2024-05", "2024-06", "2024-07", "2024-08", "2024-09"])

    def test_december_target_and_zero_reading(self):
        response = self.request(month=12, year=2024, readings=[0, 10, 20, 30, 40, 50])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["historical_months"][0], "2024-06")
        self.assertEqual(response.json()["persistence"], 50)
        self.assertIn("2024-12", response.json()["target_month"])

    def test_invalid_values_and_future_history(self):
        for values in ([1, 2, 3], [1, 2, 3, 4, 5, None], [1, 2, 3, 4, 5, -1],
                       [1, 2, 3, 4, 5, "10"], [1, 2, 3, 4, 5, True]):
            with self.subTest(values=values):
                self.assertEqual(self.request(readings=values).status_code, 422)
        self.assertEqual(self.request(month=13).status_code, 422)
        current = pd.Period(datetime.now(ZoneInfo("Asia/Colombo")).date(), freq="M") + 1
        self.assertEqual(self.request(month=current.month, year=current.year).status_code, 422)
        this_month = current - 1
        self.assertEqual(self.request(month=this_month.month, year=this_month.year).status_code, 200)

    def test_forecast_warning_and_static_api_errors(self):
        result = self.request(month=1, year=2025, readings=[10, 20, 30, 40, 50, 4000])
        self.assertEqual(result.status_code, 200)
        self.assertEqual(len(result.json()["warnings"]), 2)
        self.assertEqual(self.client.get("/api/does-not-exist").status_code, 404)


if __name__ == "__main__":
    unittest.main()
