"""Train and evaluate one-month-ahead models on the frozen Phase 2 splits."""

from pathlib import Path
import json
import platform

import catboost
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor

from data_prep import FEATURES, ROOT, SPLITS

SEED = 4371
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"


def load_split(name):
    frame = pd.read_csv(ROOT / "data" / "processed" / f"{name}.csv")
    required = {"household_ID", "month", "target_consumption", *FEATURES}
    if not required.issubset(frame.columns) or frame[list(required)].isna().any().any():
        raise ValueError(f"Missing fields or values in {name}")
    start, end = SPLITS[name]
    if not frame.month.between(start, end).all():
        raise ValueError(f"Rows outside {name} period")
    return frame


def model_input(frame, features):
    if not set(features).issubset(FEATURES) or len(features) != len(set(features)):
        raise ValueError("Unexpected or repeated model features")
    return frame.loc[:, features]


def nonnegative(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite prediction")
    return np.maximum(values, 0.0)


def metrics(actual, prediction, persistence_mae=None):
    prediction = nonnegative(prediction)
    actual = np.asarray(actual, dtype=float)
    result = {"mae": float(mean_absolute_error(actual, prediction)),
              "rmse": float(np.sqrt(mean_squared_error(actual, prediction))),
              "r2": float(r2_score(actual, prediction))}
    result["mae_improvement_vs_persistence_pct"] = (
        float(100 * (persistence_mae - result["mae"]) / persistence_mae)
        if persistence_mae and persistence_mae > 0 else None
    )
    return result


def baseline_predictions(frame):
    return {"persistence": nonnegative(frame.lag_1),
            "three_month_average": nonnegative(frame.previous_3_mean)}


def predict_saved(model_path, metadata_path, feature_values):
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    features = metadata["model_features"]
    if set(feature_values) != set(features):
        raise ValueError("Feature names do not match saved model")
    model = CatBoostRegressor()
    model.load_model(str(model_path))
    values = pd.DataFrame([[feature_values[name] for name in features]], columns=features)
    return float(nonnegative(model.predict(values))[0])


def plot_results(test, predictions, model, features, monthly):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    names = list(predictions)
    maes = [mean_absolute_error(test.target_consumption, predictions[n]) for n in names]
    plt.figure(figsize=(7, 4)); plt.bar(names, maes); plt.ylabel("Test MAE (reported units)")
    plt.xticks(rotation=20, ha="right"); plt.tight_layout()
    plt.savefig(FIGURE_DIR / "model_comparison.png", dpi=150); plt.close()

    actual = test.target_consumption.to_numpy()
    predicted = predictions["catboost"]
    plt.figure(figsize=(6, 5)); plt.hexbin(actual, predicted, gridsize=55, mincnt=1, bins="log")
    limit = max(float(actual.max()), float(predicted.max()))
    plt.plot([0, limit], [0, limit], color="red", linewidth=1)
    plt.xlabel("Actual (reported units)"); plt.ylabel("Predicted (reported units)")
    plt.colorbar(label="log count"); plt.tight_layout()
    plt.savefig(FIGURE_DIR / "actual_vs_predicted.png", dpi=150); plt.close()

    pivot = monthly.pivot(index="month", columns="model", values="mae")
    pivot.plot(figsize=(8, 4), marker="o")
    plt.ylabel("MAE (reported units)"); plt.xticks(rotation=30); plt.tight_layout()
    plt.savefig(FIGURE_DIR / "monthly_test_mae.png", dpi=150); plt.close()

    importance = pd.Series(model.get_feature_importance(), index=features).sort_values()
    importance.plot.barh(figsize=(7, 5)); plt.xlabel("CatBoost feature importance")
    plt.tight_layout(); plt.savefig(FIGURE_DIR / "feature_importance.png", dpi=150); plt.close()
    return importance.sort_values(ascending=False)


def main():
    train, validation, test = (load_split(name) for name in ("train", "validation", "test"))
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    y_train, y_val, y_test = (frame.target_consumption for frame in (train, validation, test))
    tree_params = {"max_depth": 8, "min_samples_leaf": 30, "random_state": SEED}
    tree = DecisionTreeRegressor(**tree_params).fit(model_input(train, FEATURES), y_train)
    val_predictions = baseline_predictions(validation)
    val_predictions["decision_tree"] = nonnegative(tree.predict(model_input(validation, FEATURES)))
    val_persistence_mae = mean_absolute_error(y_val, val_predictions["persistence"])

    tuning = []
    candidates = []
    for depth in (4, 6, 8):
        for rate in (0.03, 0.1):
            params = {"iterations": 500, "depth": depth, "learning_rate": rate,
                      "loss_function": "MAE", "eval_metric": "MAE", "random_seed": SEED,
                      "thread_count": -1, "verbose": False, "allow_writing_files": False}
            model = CatBoostRegressor(**params)
            model.fit(model_input(train, FEATURES), y_train,
                      eval_set=(model_input(validation, FEATURES), y_val), early_stopping_rounds=40)
            score = metrics(y_val, model.predict(model_input(validation, FEATURES)), val_persistence_mae)
            entry = {"depth": depth, "learning_rate": rate, "max_iterations": 500,
                     "best_iteration": model.get_best_iteration(), "validation_mae": score["mae"]}
            tuning.append(entry); candidates.append((score["mae"], depth, rate, model))
            print(entry, flush=True)
    best_score, best_depth, best_rate, best_model = min(candidates, key=lambda item: item[0])
    reduced_features = [name for name in FEATURES if name != "target_year"]
    reduced = CatBoostRegressor(iterations=500, depth=best_depth, learning_rate=best_rate,
                                loss_function="MAE", eval_metric="MAE", random_seed=SEED,
                                thread_count=-1, verbose=False, allow_writing_files=False)
    reduced.fit(model_input(train, reduced_features), y_train,
                eval_set=(model_input(validation, reduced_features), y_val), early_stopping_rounds=40)
    reduced_score = metrics(y_val, reduced.predict(model_input(validation, reduced_features)), val_persistence_mae)["mae"]
    tuning.append({"depth": best_depth, "learning_rate": best_rate, "max_iterations": 500,
                   "best_iteration": reduced.get_best_iteration(), "validation_mae": reduced_score,
                   "feature_comparison": "without_target_year"})
    use_reduced = reduced_score < best_score
    selected_model = reduced if use_reduced else best_model
    selected_features = reduced_features if use_reduced else FEATURES
    val_predictions["catboost"] = nonnegative(selected_model.predict(model_input(validation, selected_features)))
    validation_metrics = {name: metrics(y_val, pred, val_persistence_mae) for name, pred in val_predictions.items()}

    # The test CSV is loaded above, but selection uses validation metrics only.
    selection = {"model_features": selected_features,
                 "selected_hyperparameters": {"depth": best_depth, "learning_rate": best_rate,
                                               "max_iterations": 500, "best_iteration": selected_model.get_best_iteration(),
                                               "early_stopping_rounds": 40, "loss_function": "MAE", "eval_metric": "MAE"},
                 "selection_basis": "lowest validation MAE; reduced feature set only if strictly better",
                 "validation_mae": validation_metrics["catboost"]["mae"],
                 "training_period": list(SPLITS["train"]), "validation_period": list(SPLITS["validation"]),
                 "test_period": list(SPLITS["test"]), "random_seed": SEED,
                 "package_versions": {"python": platform.python_version(), "pandas": pd.__version__,
                                      "numpy": np.__version__, "scikit-learn": sklearn.__version__,
                                      "catboost": catboost.__version__, "matplotlib": matplotlib.__version__},
                 "unit_limitation": "Published monthly consumption says kW; kWh is unverified. No conversion.",
                 "prediction_postprocessing": "Clip all finite model and baseline predictions at zero."}
    metadata_path = MODEL_DIR / "model_metadata.json"
    metadata_path.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    selected_model.save_model(str(MODEL_DIR / "catboost_model.cbm"))
    pd.DataFrame(tuning).to_csv(REPORT_DIR / "tuning_results.csv", index=False)

    test_predictions = baseline_predictions(test)
    test_predictions["decision_tree"] = nonnegative(tree.predict(model_input(test, FEATURES)))
    test_predictions["catboost"] = nonnegative(selected_model.predict(model_input(test, selected_features)))
    test_persistence_mae = mean_absolute_error(y_test, test_predictions["persistence"])
    test_metrics = {name: metrics(y_test, pred, test_persistence_mae) for name, pred in test_predictions.items()}
    comparison = pd.DataFrame([{"split": split, "model": name, **scores}
                               for split, results in (("validation", validation_metrics), ("test", test_metrics))
                               for name, scores in results.items()])
    comparison.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    monthly = pd.DataFrame([{"month": month, "model": name,
                             **metrics(y_test[mask], pred[mask],
                                       mean_absolute_error(y_test[mask], test_predictions["persistence"][mask]))}
                            for month in sorted(test.month.unique())
                            for name, pred in test_predictions.items()
                            for mask in [test.month.eq(month).to_numpy()]])
    monthly.to_csv(REPORT_DIR / "monthly_test_metrics.csv", index=False)
    importance = plot_results(test, test_predictions, selected_model, selected_features, monthly)
    output = {"selection": selection, "validation": validation_metrics, "test": test_metrics,
              "split_rows": {"train": len(train), "validation": len(validation), "test": len(test)},
              "feature_importance": importance.to_dict(), "decision_tree_hyperparameters": tree_params}
    (REPORT_DIR / "metrics.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selection": selection, "validation": validation_metrics, "test": test_metrics}, indent=2))


if __name__ == "__main__":
    main()
