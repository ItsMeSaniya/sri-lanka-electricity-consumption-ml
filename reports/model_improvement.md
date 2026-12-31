# Residual and longer-history model comparison

The original three-month experiment remains unchanged. Its May–October 2024 results were already seen, so that period is used here only for a **retrospective test-period comparison**, not an untouched holdout. Development and selection used target months January 2023–April 2024. The source has 25 months of monthly history, is limited to LECO households, and still describes monthly energy ambiguously as “kW”; these are reported consumption units, not verified kWh.

`src/improve_model.py` fixes its candidate set, folds, weights, iteration count and lowest pooled out-of-fold MAE selection rule before fitting. It uses the original Phase 2 three-month features, plus experimental six-month features made directly from the unchanged raw file. Each six-month row requires six valid, consecutive readings strictly before the target. No household ID, future reading or whole-household series statistic is a model input. Residual CatBoost fits `target_consumption - lag_1` and predicts `max(0, lag_1 + weight × predicted_residual)`; direct CatBoost predicts consumption and is clipped at zero. The four tested residual weights were 0.25, 0.50, 0.75 and 1.00. All models use MAE loss, seed 4371 and 300 fixed CPU iterations. Outer validation folds do not control stopping.

| History | Total eligible rows | Fold 1 train / validation | Fold 2 train / validation | Fold 3 train / validation |
|---|---:|---:|---:|---:|
| Three months, full cohort | 88,518 | 24,143 / 12,104 | 36,247 / 12,066 | 48,313 / 16,079 |
| Six months and common comparison cohort | 76,149 | 11,993 / 12,044 | 24,037 / 12,044 | 36,081 / 16,024 |

Folds train through June, September and December 2023, and validate on July–September 2023, October–December 2023 and January–April 2024 respectively. **All candidate comparisons below use the identical 40,112 six-month-eligible validation rows**, including the three-month models. Twelve-month history has no eligible training rows through June or September 2023, and only 11,889 through December 2023. That leaves inadequate coverage for these three folds, so no twelve-month model was trained.

| Best candidate in each family | Pooled MAE | RMSE | R² | MAE improvement vs persistence |
|---|---:|---:|---:|---:|
| Persistence | 18.715 | 45.258 | 0.864 | 0% |
| Three-month residual, depth 4, rate 0.1, weight 0.5 | 18.268 | 43.950 | 0.872 | 2.39% |
| Six-month direct, depth 6, rate 0.03 | 19.570 | 47.350 | 0.852 | −4.57% |
| **Six-month residual, depth 6, rate 0.03, weight 0.5** | **18.209** | **44.137** | **0.871** | **2.71%** |

The selected six-month model improved MAE over persistence in all three folds: 1.89%, 2.94% and 3.12%, with fold MAEs 18.044, 18.212 and 18.331. It improved in 9 of 10 development months; July 2023 was slightly worse (−0.10%). Pooled RMSE was also lower than persistence. The six-month winner beats the best three-month residual model by only 0.059 MAE (about 0.3%), so the extra history requirement has a modest measured benefit. The fixed selection rule chose the lowest MAE; this small margin and the simpler three-month alternative should be considered in application design. Full candidates, folds and monthly results are in `improvement_results.csv`, `improvement_fold_results.csv` and `improvement_monthly_metrics.csv`.

After selection, the chosen model was fitted once on six-month-eligible January 2023–April 2024 rows and saved separately as `models/improved_catboost.cbm`. The [metadata](../models/improved_model_metadata.json) gives the exact 17 ordered features, correction weight and inference policy. On 24,044 six-month-eligible May–October 2024 rows, retrospective MAE was **19.082** versus **19.333** for persistence, a **1.30% improvement**. The model's RMSE was 46.742 versus persistence's 47.452, and R² was 0.874 versus 0.871. Four of six retrospective months improved; June (−0.09%) and October (−3.27%) did not. This result did not feed back into selection. See `improvement_metrics.json` and `improvement_retrospective_monthly.csv` for exact values.

The predefined development targets (at least 1% pooled MAE improvement, improvement in two folds, reasonable monthly consistency and no major RMSE deterioration) were met on the common cohort. The retrospective result is encouraging but cannot establish independent future-period accuracy because this period was previously inspected. The same households recur across folds, and there is no evidence here for new households or for 2025–2026. A user would need six consecutive completed monthly readings for this saved model; persistence remains a simple fallback when history is shorter. No household-level prediction file was saved.

Reproduce with `python src/improve_model.py` and test with `python -m unittest discover -s tests -v` after installing `requirements.txt`. This reruns the bounded search using the existing Phase 2 processed splits for three-month rows and the unchanged raw CSV for experimental six-month rows.
