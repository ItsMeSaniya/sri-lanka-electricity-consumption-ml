# Monthly data preparation

Run `python src/data_prep.py` from the project root. It reads the unchanged local `data/raw/monthly_consumption.csv`, writes `train.csv`, `validation.csv`, `test.csv` and `preparation_summary.json` under ignored `data/processed/`. Requires Python and pandas; no model is fitted.

The source contains 101,575 household-month records for 4,063 households, October 2022 through October 2024. The exact source columns are `household_ID`, `month` and `consumption`. Dates parse as month-end `YYYY-MM-DD`. Of the consumption fields, 590 are blank and remain missing; 57 comma-grouped integers are normalized before parsing. Recorded zeros (2,332) remain zeros. There are no duplicate rows or household-month keys, invalid dates, negative readings or other invalid numeric tokens. Invalid keys, dates, readings or duplicate household-month keys cause the script to fail with counts rather than silently repair them.

The publisher describes monthly consumption as “kW”, although monthly energy would conventionally be kWh. The preparation retains the original numbers without conversion and labels the target `target_consumption`; the physical unit remains unverified. Month-end labels may represent billing cycles rather than identical calendar-month intervals. Persistent zeros and high readings have not been judged erroneous.

Each prediction row targets one household's recorded consumption in month *m*. Only months *m−1*, *m−2* and *m−3* supply consumption features: `lag_1`, `lag_2`, `lag_3`, their mean/minimum/maximum and population standard deviation (`ddof=0`), plus `change_1_2 = lag_1 − lag_2` and `change_2_3 = lag_2 − lag_3`. `target_month_number`, `target_quarter` and `target_year` are known calendar features for *m*. The three historical months must be consecutive and valid, and the target must be valid. `household_ID` and `month` are retained only as record keys; neither is in the `model_features` list. No target or future reading enters a consumption feature.

| Partition by target month | Rows |
|---|---:|
| Training: January–December 2023 | 48,313 |
| Validation: January–April 2024 | 16,079 |
| Testing: May–October 2024 | 24,126 |
| Total eligible | 88,518 |

October–December 2022 provide initial history. Later rows can use earlier observed months as lags across split boundaries; the split is by target month. The output retains household-level derived records and is ignored by Git pending a separate redistribution decision. The dataset is historical and drawn from LECO households, so results may not generalize to present-day or nationwide usage. These counts establish preparation eligibility, not model performance.
