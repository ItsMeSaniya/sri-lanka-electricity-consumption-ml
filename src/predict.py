"""Prepare six user readings and predict with the saved residual CatBoost model."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from improve_model import SIX_FEATURES, reconstruct

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models/improved_catboost.cbm"
METADATA_PATH = ROOT / "models/improved_model_metadata.json"


def build_features(readings, latest_month):
    """Readings are oldest to newest; the target is the next calendar month."""
    if len(readings) != 6:
        raise ValueError("Enter exactly six consecutive monthly readings.")
    values = []
    for reading in readings:
        if reading is None or isinstance(reading, bool) or str(reading).strip() == "":
            raise ValueError("Every monthly reading is required.")
        try:
            number = float(reading)
        except (TypeError, ValueError) as error:
            raise ValueError("Readings must be numeric.") from error
        if not math.isfinite(number) or number < 0:
            raise ValueError("Readings must be finite and nonnegative.")
        values.append(number)
    try:
        latest = pd.Period(latest_month, freq="M")
    except (TypeError, ValueError) as error:
        raise ValueError("Select a valid latest completed month.") from error
    target = latest + 1
    lags = list(reversed(values))
    recent = np.array(lags[:3])
    earlier = np.array(lags[3:])
    all_six = np.array(lags)
    features = {f"lag_{index}": value for index, value in enumerate(lags, 1)}
    features.update({
        "previous_3_mean": float(recent.mean()),
        "previous_6_mean": float(all_six.mean()),
        "previous_6_median": float(np.median(all_six)),
        "previous_6_min": float(all_six.min()),
        "previous_6_max": float(all_six.max()),
        "previous_6_std": float(all_six.std(ddof=0)),
        "change_1_2": lags[0] - lags[1],
        "change_2_3": lags[1] - lags[2],
        "recent_vs_earlier_mean": float(recent.mean() - earlier.mean()),
        "target_month_number": target.month,
        "target_quarter": target.quarter,
    })
    return features, target


def load_model(model_path=MODEL_PATH, metadata_path=METADATA_PATH):
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    features = metadata["features"]
    if features != SIX_FEATURES or metadata["history_months"] != 6:
        raise ValueError("Saved metadata does not match six-month feature engineering.")
    model = CatBoostRegressor()
    model.load_model(str(model_path))
    if list(model.feature_names_) != features:
        raise ValueError("Saved CatBoost feature order differs from metadata.")
    if metadata["method"] != "residual":
        raise ValueError("Expected a residual prediction model.")
    return model, metadata


def predict(readings, latest_month, model, metadata):
    features, target = build_features(readings, latest_month)
    ordered = metadata["features"]
    if ordered != SIX_FEATURES or list(model.feature_names_) != ordered:
        raise ValueError("Model feature order does not match the application.")
    frame = pd.DataFrame([[features[name] for name in ordered]], columns=ordered)
    residual = model.predict(frame)
    if not np.isfinite(residual).all():
        raise ValueError("Model returned a non-finite result.")
    estimate = float(reconstruct([features["lag_1"]], residual,
                                 metadata["method"], metadata["correction_weight"])[0])
    return {"target_month": str(target), "estimate": estimate,
            "persistence": features["lag_1"], "difference": estimate - features["lag_1"]}
