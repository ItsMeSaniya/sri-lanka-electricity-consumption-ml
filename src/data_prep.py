"""Prepare leakage-safe monthly household electricity prediction rows.

The publisher calls monthly consumption 'kW', although monthly energy is normally
expressed in kWh. Values are retained as published; no unit conversion is made.
"""

from pathlib import Path
import argparse
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "lag_1", "lag_2", "lag_3", "previous_3_mean", "previous_3_min",
    "previous_3_max", "previous_3_std", "change_1_2", "change_2_3",
    "target_month_number", "target_quarter", "target_year",
]
SPLITS = {
    "train": ("2023-01", "2023-12"),
    "validation": ("2024-01", "2024-04"),
    "test": ("2024-05", "2024-10"),
}


def clean_monthly(path: Path) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    expected = ["household_ID", "month", "consumption"]
    if list(raw.columns) != expected:
        raise ValueError(f"Expected columns {expected}; found {list(raw.columns)}")

    ids = raw.household_ID.str.strip()
    dates = pd.to_datetime(raw.month.str.strip(), format="%Y-%m-%d", errors="coerce")
    readings = raw.consumption.str.strip()
    grouped = readings.str.fullmatch(r"[0-9]{1,3}(?:,[0-9]{3})+")
    normalized = readings.where(~grouped, readings.str.replace(",", "", regex=False))
    values = pd.to_numeric(normalized.replace("", pd.NA), errors="coerce")

    issues = {
        "raw_rows": len(raw),
        "households": int(ids.nunique()),
        "missing_readings": int(readings.eq("").sum()),
        "thousands_separator_readings": int(grouped.sum()),
        "invalid_readings": int((values.isna() & readings.ne("")).sum()),
        "blank_household_ids": int(ids.eq("").sum()),
        "invalid_dates": int(dates.isna().sum()),
        "non_month_end_dates": int((dates.notna() & ~dates.dt.is_month_end).sum()),
        "negative_readings": int(values.lt(0).sum()),
        "zero_readings": int(values.eq(0).sum()),
        "duplicate_rows": int(raw.duplicated().sum()),
        "duplicate_household_months": int(pd.DataFrame({"id": ids, "month": dates.dt.to_period("M")}).duplicated().sum()),
    }
    fatal = ("blank_household_ids", "invalid_dates", "non_month_end_dates", "invalid_readings",
             "negative_readings", "duplicate_household_months")
    if any(issues[key] for key in fatal):
        raise ValueError(f"Invalid source records: {issues}")

    frame = pd.DataFrame({"household_ID": ids, "month": dates.dt.to_period("M"), "consumption": values})
    frame = frame.sort_values(["household_ID", "month"]).reset_index(drop=True)
    issues["first_month"] = str(frame.month.min())
    issues["last_month"] = str(frame.month.max())
    return frame, issues


def make_prediction_rows(clean: pd.DataFrame) -> pd.DataFrame:
    """Each row predicts its target month using the three preceding calendar months."""
    frame = clean.sort_values(["household_ID", "month"]).copy()
    groups = frame.groupby("household_ID", sort=False)
    for lag in (1, 2, 3):
        frame[f"lag_{lag}"] = groups.consumption.shift(lag)
        frame[f"month_lag_{lag}"] = groups.month.shift(lag)

    consecutive = pd.Series(True, index=frame.index)
    for lag in (1, 2, 3):
        consecutive &= frame[f"month_lag_{lag}"] == frame.month - lag
    valid = consecutive & frame[["consumption", "lag_1", "lag_2", "lag_3"]].notna().all(axis=1)
    frame = frame.loc[valid].copy()
    prior = frame[["lag_1", "lag_2", "lag_3"]]
    frame["previous_3_mean"] = prior.mean(axis=1)
    frame["previous_3_min"] = prior.min(axis=1)
    frame["previous_3_max"] = prior.max(axis=1)
    frame["previous_3_std"] = prior.std(axis=1, ddof=0)
    frame["change_1_2"] = frame.lag_1 - frame.lag_2
    frame["change_2_3"] = frame.lag_2 - frame.lag_3
    frame["target_month_number"] = frame.month.dt.month
    frame["target_quarter"] = frame.month.dt.quarter
    frame["target_year"] = frame.month.dt.year
    frame["month"] = frame.month.astype(str)
    return frame[["household_ID", "month", *FEATURES, "consumption"]].rename(
        columns={"consumption": "target_consumption"}
    ).reset_index(drop=True)


def split_chronologically(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        name: rows.loc[rows.month.between(start, end)].copy()
        for name, (start, end) in SPLITS.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw/monthly_consumption.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    clean, checks = clean_monthly(args.input)
    rows = make_prediction_rows(clean)
    splits = split_chronologically(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        split.to_csv(args.output / f"{name}.csv", index=False)
    summary = {**checks, "eligible_rows": len(rows), "splits": {k: len(v) for k, v in splits.items()},
               "excluded_outside_splits": len(rows) - sum(map(len, splits.values())),
               "model_features": FEATURES}
    (args.output / "preparation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
