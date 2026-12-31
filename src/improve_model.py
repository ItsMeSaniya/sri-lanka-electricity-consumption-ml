"""Bounded expanding-window comparison of residual and longer-history CatBoost."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from data_prep import FEATURES, ROOT, clean_monthly

SEED = 4371
ITERATIONS = 300  # Fixed in every fold; outer validation never controls stopping.
WEIGHTS = (0.25, 0.50, 0.75, 1.00)
FOLDS = (
    ("fold_1", "2023-01", "2023-06", "2023-07", "2023-09"),
    ("fold_2", "2023-01", "2023-09", "2023-10", "2023-12"),
    ("fold_3", "2023-01", "2023-12", "2024-01", "2024-04"),
)
SIX_FEATURES = ["lag_1", "lag_2", "lag_3", "lag_4", "lag_5", "lag_6",
                "previous_3_mean", "previous_6_mean", "previous_6_median",
                "previous_6_min", "previous_6_max", "previous_6_std",
                "change_1_2", "change_2_3", "recent_vs_earlier_mean",
                "target_month_number", "target_quarter"]
FEATURE_DEFINITIONS = {
    **{f"lag_{lag}": f"Recorded consumption {lag} completed month(s) before target"
       for lag in range(1, 7)},
    "previous_3_mean": "Mean of lags 1–3",
    "previous_3_min": "Minimum of lags 1–3",
    "previous_3_max": "Maximum of lags 1–3",
    "previous_3_std": "Population standard deviation of lags 1–3",
    "previous_6_mean": "Mean of lags 1–6",
    "previous_6_median": "Median of lags 1–6",
    "previous_6_min": "Minimum of lags 1–6",
    "previous_6_max": "Maximum of lags 1–6",
    "previous_6_std": "Population standard deviation of lags 1–6",
    "change_1_2": "lag_1 minus lag_2",
    "change_2_3": "lag_2 minus lag_3",
    "recent_vs_earlier_mean": "Mean of lags 1–3 minus mean of lags 4–6",
    "target_month_number": "Calendar month number of predicted month",
    "target_quarter": "Calendar quarter of predicted month",
    "target_year": "Calendar year of predicted month",
}
# Frozen before execution: four residual three-month settings and two each for
# direct and residual six-month models. All are compared on six-month rows.
CANDIDATES = [
    {"name": f"residual_3_d{depth}_r{rate}", "history": 3, "method": "residual",
     "depth": depth, "learning_rate": rate}
    for depth in (4, 6) for rate in (0.03, 0.1)
] + [
    {"name": f"{method}_6_d{depth}_r0.03", "history": 6, "method": method,
     "depth": depth, "learning_rate": 0.03}
    for method in ("direct", "residual") for depth in (4, 6)
]


def make_six_month_rows(clean):
    """Create complete six-month histories using only earlier monthly readings."""
    frame = clean.sort_values(["household_ID", "month"]).copy()
    grouped = frame.groupby("household_ID", sort=False)
    valid = frame.consumption.notna()
    for lag in range(1, 7):
        frame[f"lag_{lag}"] = grouped.consumption.shift(lag)
        prior_month = grouped.month.shift(lag)
        valid &= prior_month.eq(frame.month - lag) & frame[f"lag_{lag}"].notna()
    frame = frame.loc[valid].copy()
    recent = frame[[f"lag_{lag}" for lag in range(1, 4)]]
    earlier = frame[[f"lag_{lag}" for lag in range(4, 7)]]
    six = frame[[f"lag_{lag}" for lag in range(1, 7)]]
    frame["previous_3_mean"] = recent.mean(axis=1)
    frame["previous_6_mean"] = six.mean(axis=1)
    frame["previous_6_median"] = six.median(axis=1)
    frame["previous_6_min"] = six.min(axis=1)
    frame["previous_6_max"] = six.max(axis=1)
    frame["previous_6_std"] = six.std(axis=1, ddof=0)
    frame["change_1_2"] = frame.lag_1 - frame.lag_2
    frame["change_2_3"] = frame.lag_2 - frame.lag_3
    frame["recent_vs_earlier_mean"] = recent.mean(axis=1) - earlier.mean(axis=1)
    frame["target_month_number"] = frame.month.dt.month
    frame["target_quarter"] = frame.month.dt.quarter
    frame["month"] = frame.month.astype(str)
    return frame[["household_ID", "month", *SIX_FEATURES, "consumption"]].rename(
        columns={"consumption": "target_consumption"}).reset_index(drop=True)


def reconstruct(lag_1, model_output, method, weight=1.0):
    output = np.asarray(model_output, dtype=float)
    prediction = np.asarray(lag_1, dtype=float) + weight * output if method == "residual" else output
    if not np.isfinite(prediction).all():
        raise ValueError("Non-finite prediction")
    return np.maximum(prediction, 0)


def fit_candidate(candidate, training, features):
    target = training.target_consumption
    if candidate["method"] == "residual":
        target = target - training.lag_1
    model = CatBoostRegressor(iterations=ITERATIONS, depth=candidate["depth"],
                              learning_rate=candidate["learning_rate"], loss_function="MAE",
                              random_seed=SEED, thread_count=-1, verbose=False,
                              allow_writing_files=False)
    model.fit(training[features], target)
    return model


def scores(actual, predicted, baseline_mae):
    mae = float(mean_absolute_error(actual, predicted))
    return {"mae": mae, "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
            "r2": float(r2_score(actual, predicted)),
            "improvement_pct": 100 * (baseline_mae - mae) / baseline_mae}


def load_saved(model_path, metadata_path, feature_values):
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    features = metadata["features"]
    if set(feature_values) != set(features):
        raise ValueError("Input features differ from saved model")
    model = CatBoostRegressor()
    model.load_model(str(model_path))
    frame = pd.DataFrame([[feature_values[name] for name in features]], columns=features)
    output = model.predict(frame)
    return float(reconstruct([feature_values["lag_1"]], output,
                             metadata["method"], metadata["correction_weight"])[0])


def main():
    report = ROOT / "reports"
    models = ROOT / "models"
    report.mkdir(exist_ok=True)
    models.mkdir(exist_ok=True)
    clean, _ = clean_monthly(ROOT / "data/raw/monthly_consumption.csv")
    three = pd.concat(
        [pd.read_csv(ROOT / f"data/processed/{name}.csv") for name in ("train", "validation", "test")],
        ignore_index=True,
    )
    six = make_six_month_rows(clean)
    keys = six[["household_ID", "month"]]
    common_three = three.merge(keys, on=["household_ID", "month"], how="inner", validate="one_to_one")
    if len(common_three) != len(six):
        raise ValueError("Three- and six-month common cohorts differ")
    frames = {3: common_three, 6: six}
    twelve_counts = {}
    source = clean.sort_values(["household_ID", "month"]).copy()
    group = source.groupby("household_ID", sort=False)
    complete = source.consumption.notna()
    for lag in range(1, 13):
        complete &= group.consumption.shift(lag).notna() & group.month.shift(lag).eq(source.month - lag)
    for _, tr_start, tr_end, _, _ in FOLDS:
        twelve_counts[tr_end] = int((complete & source.month.astype(str).between(tr_start, tr_end)).sum())

    records = []
    predictions = {}
    fold_counts = {}
    for fold, tr_start, tr_end, va_start, va_end in FOLDS:
        fold_counts[fold] = {}
        for history in (3, 6):
            frame = frames[history]
            training = frame.loc[frame.month.between(tr_start, tr_end)]
            validation = frame.loc[frame.month.between(va_start, va_end)]
            fold_counts[fold][f"history_{history}_train"] = len(training)
            fold_counts[fold][f"history_{history}_validation"] = len(validation)
        for candidate in CANDIDATES:
            frame = frames[candidate["history"]]
            training = frame.loc[frame.month.between(tr_start, tr_end)]
            validation = frame.loc[frame.month.between(va_start, va_end)]
            features = FEATURES if candidate["history"] == 3 else SIX_FEATURES
            model = fit_candidate(candidate, training, features)
            raw = model.predict(validation[features])
            for weight in (WEIGHTS if candidate["method"] == "residual" else (1.0,)):
                name = f"{candidate['name']}_w{weight:.2f}"
                pred = reconstruct(validation.lag_1, raw, candidate["method"], weight)
                predictions.setdefault(name, []).append((validation.month.to_numpy(), validation.target_consumption.to_numpy(),
                                                          validation.lag_1.to_numpy(), pred))
                baseline_mae = mean_absolute_error(validation.target_consumption, validation.lag_1)
                records.append({"candidate": name, "fold": fold, "history": candidate["history"],
                                "method": candidate["method"], "depth": candidate["depth"],
                                "learning_rate": candidate["learning_rate"], "iterations": ITERATIONS,
                                "weight": weight, "n": len(validation),
                                **scores(validation.target_consumption, pred, baseline_mae)})
            print(fold, candidate["name"], flush=True)
    baseline_chunks = []
    for fold, tr_start, tr_end, va_start, va_end in FOLDS:
        validation = six.loc[six.month.between(va_start, va_end)]
        actual = validation.target_consumption.to_numpy()
        baseline = validation.lag_1.to_numpy()
        baseline_chunks.append((validation.month.to_numpy(), actual, baseline, baseline))
        baseline_mae = mean_absolute_error(actual, baseline)
        records.append({"candidate": "persistence", "fold": fold, "history": 6,
                        "method": "baseline", "depth": np.nan, "learning_rate": np.nan,
                        "iterations": 0, "weight": 0, "n": len(validation),
                        **scores(actual, baseline, baseline_mae)})
    predictions["persistence"] = baseline_chunks
    fold_table = pd.DataFrame(records)
    fold_table.to_csv(report / "improvement_fold_results.csv", index=False)
    pooled = []
    monthly = []
    for name, chunks in predictions.items():
        months, actual, baseline, pred = (np.concatenate(items) for items in zip(*chunks))
        baseline_mae = mean_absolute_error(actual, baseline)
        pooled.append({"candidate": name, "n": len(actual), **scores(actual, pred, baseline_mae),
                       "improved_folds": int((fold_table.loc[fold_table.candidate.eq(name), "improvement_pct"] > 0).sum())})
        for month in sorted(set(months)):
            mask = months == month
            monthly.append({"candidate": name, "month": month, "n": int(mask.sum()),
                            **scores(actual[mask], pred[mask], mean_absolute_error(actual[mask], baseline[mask]))})
    pooled_table = pd.DataFrame(pooled).sort_values(["mae", "candidate"])
    pooled_table.to_csv(report / "improvement_results.csv", index=False)
    pd.DataFrame(monthly).to_csv(report / "improvement_monthly_metrics.csv", index=False)
    chosen = pooled_table.loc[pooled_table.candidate.ne("persistence")].iloc[0]
    candidate_name = chosen.candidate.rsplit("_w", 1)[0]
    config = next(c for c in CANDIDATES if c["name"] == candidate_name)
    weight = float(chosen.candidate.rsplit("_w", 1)[1])
    features = FEATURES if config["history"] == 3 else SIX_FEATURES
    baseline_dev = float(mean_absolute_error(
        np.concatenate([item[1] for item in predictions[chosen.candidate]]),
        np.concatenate([item[2] for item in predictions[chosen.candidate]])))
    targets_met = bool(chosen.improvement_pct >= 1 and chosen.improved_folds >= 2)
    selection = {"candidate": chosen.candidate, "history_months": config["history"],
                 "features": features, "feature_definitions": {name: FEATURE_DEFINITIONS[name] for name in features},
                 "method": config["method"], "correction_weight": weight,
                 "hyperparameters": {"depth": config["depth"], "learning_rate": config["learning_rate"],
                                     "iterations": ITERATIONS, "loss_function": "MAE", "random_seed": SEED},
                 "development_folds": FOLDS, "final_training_period": ["2023-01", "2024-04"],
                 "retrospective_test_period": ["2024-05", "2024-10"],
                 "postprocessing": "max(0, lag_1 + weight * predicted_residual) for residual; max(0, direct prediction) otherwise",
                 "unit_limitation": "Source says kW for monthly consumption; kWh is unverified; no conversion",
                 "selection_metric": "lowest pooled out-of-fold MAE on common six-month cohort",
                 "development_persistence_mae": baseline_dev,
                 "development_improvement_targets_met": targets_met}
    (models / "improved_model_metadata.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")

    frame = frames[config["history"]]
    training = frame.loc[frame.month.between("2023-01", "2024-04")]
    # Test predictions are computed only after the development selection is frozen.
    final_model = fit_candidate(config, training, features)
    final_model.save_model(str(models / "improved_catboost.cbm"))
    test = frame.loc[frame.month.between("2024-05", "2024-10")]
    test_pred = reconstruct(test.lag_1, final_model.predict(test[features]), config["method"], weight)
    test_baseline_mae = mean_absolute_error(test.target_consumption, test.lag_1)
    test_scores = scores(test.target_consumption, test_pred, test_baseline_mae)
    test_monthly = []
    for month in sorted(test.month.unique()):
        subset = test.month.eq(month)
        test_monthly.append({"month": month, "n": int(subset.sum()),
                             **scores(test.loc[subset, "target_consumption"], test_pred[subset],
                                      mean_absolute_error(test.loc[subset, "target_consumption"], test.loc[subset, "lag_1"]))})
    pd.DataFrame(test_monthly).to_csv(report / "improvement_retrospective_monthly.csv", index=False)
    result = {"three_month_rows": len(three), "six_month_rows": len(six),
              "fold_counts": fold_counts, "twelve_month_training_counts": twelve_counts,
              "selected": selection, "pooled_development": chosen.to_dict(),
              "retrospective_test": {"n": len(test), "persistence_mae": float(test_baseline_mae), **test_scores}}
    (report / "improvement_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
