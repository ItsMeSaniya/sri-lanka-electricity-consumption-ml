"""Export the saved model's six-month forecasting cohort without identifiers."""

import argparse
import json
from pathlib import Path

import pandas as pd

from data_prep import ROOT, clean_monthly
from improve_model import SIX_FEATURES, make_six_month_rows


def export_dataset(output_dir: Path, input_path: Path = ROOT / "data/raw/monthly_consumption.csv") -> Path:
    if output_dir.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("The publication output directory must be outside the application repository")
    metadata = json.loads((ROOT / "models/improved_model_metadata.json").read_text(encoding="utf-8"))
    features = metadata["features"]
    if features != SIX_FEATURES or set(features) != set(metadata["feature_definitions"]):
        raise ValueError("Saved feature metadata differs from six-month preparation")

    clean, _ = clean_monthly(input_path)
    rows = make_six_month_rows(clean)
    training_start, training_end = metadata["final_training_period"]
    evaluation_start, evaluation_end = metadata["retrospective_test_period"]
    selected = []
    for name, start, end in (
        ("final_training", training_start, training_end),
        ("retrospective_evaluation", evaluation_start, evaluation_end),
    ):
        part = rows.loc[rows.month.between(start, end), ["month", *features, "target_consumption"]].copy()
        part["split"] = name
        selected.append(part.sample(frac=1, random_state=4371).reset_index(drop=True))
    release = pd.concat(selected, ignore_index=True)
    if len(release) != len(rows):
        raise ValueError("Some eligible prediction rows are outside the documented splits")

    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "sri_lanka_electricity_forecasting.csv"
    release.to_csv(destination, index=False)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(export_dataset(args.output_dir))


if __name__ == "__main__":
    main()
