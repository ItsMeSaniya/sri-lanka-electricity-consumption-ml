# Sri Lankan Household Electricity Consumption Prediction

CM4371 — Machine Learning & Pattern Recognition  
Dahemneth W.M.S.S - 224031A

This project studies one-month-ahead household electricity consumption prediction with the Sri Lankan RECON-SL dataset. The monthly records cover 4,063 LECO households from October 2022 to October 2024. The data are available from [LIRNEasia's repository](https://github.com/LIRNEasia/SL_electricity_consumption) and [Zenodo](https://zenodo.org/records/15023048) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit: Algama et al., *Residential Electricity Consumption: Dataset Combining Multi-round Longitudinal Surveys and Energy Provider Data* (2025), https://doi.org/10.21227/n1dk-q860; LIRNEasia and LECO. Local preparation parses numbers and creates lagged features without converting source values.

The initial experiment used three consecutive monthly readings and compared persistence, a three-month average, a decision tree and CatBoost. Persistence had the lowest test MAE: 19.402 reported units, versus 20.568 for CatBoost. A later development-only investigation compared residual learning and six-month histories. It selected a six-month residual CatBoost using 17 input features, depth 6, learning rate 0.03, 300 iterations and a 0.50 residual correction weight. It improved pooled development MAE by 2.71% over persistence on the same eligible rows. Its retrospective May–October 2024 MAE improved by 1.30%. That period had already been examined in the initial experiment, so it is not an independent future-period holdout. The two experiments use different eligible cohorts; their MAE values should not be compared directly.

## WattAhead LK web application

WattAhead LK is the React interface for the saved six-month residual CatBoost model. The forecast defaults to the current month in Sri Lanka. Choose a **forecast month and year**, then enter the six preceding completed monthly consumption readings from oldest to newest. Changing the date clears the readings and result. The sample button loads April–September 2024 readings for an October 2024 forecast. The result shows the model estimate, the latest-reading persistence estimate and a chart. You can optionally compare the forecast with the actual reading after the bill arrives. Model Insights presents the recorded aggregate evaluation; About describes the dataset and limitations.

Install and launch from the repository root in PowerShell:

```powershell
python -m pip install -r requirements.txt
cd frontend
npm ci
npm run build
cd ..
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. The built frontend and API share this address; no second server is needed. The app loads only the saved model, metadata and aggregate evaluation files. It does not need household datasets and does not retrain on launch or prediction. Node.js and npm are needed for the frontend build, not for serving an already built copy.

For frontend development, keep the FastAPI command running and use `cd frontend; npm run dev` in another terminal. Open the Vite address shown there; Vite proxies `/api` to FastAPI. Run checks with `python -m unittest discover -s tests -v` from the root, and `npm test` plus `npm run build` from `frontend`.

The earlier Streamlit interface remains available with `python -m streamlit run app.py` as a local fallback. It asks for the **latest historical month**, whereas WattAhead LK asks for the **target forecast month**.

For experiment reproduction with local data, run `python src/data_prep.py` to recreate the original processed splits, `python src/train_model.py` for the initial experiment, or `python src/improve_model.py` for the bounded improvement search. Training commands do retrain models. Run tests with `python -m unittest discover -s tests -v`. Raw and processed household records are excluded from Git.

See [data preparation](reports/data_preparation.md), [initial model training](reports/model_training.md) and [model improvement](reports/model_improvement.md) for methods and results. The source's kW/kWh label is unresolved, so the app reports source values as consumption units without conversion. It does not estimate bill cost, and no accuracy has been demonstrated beyond October 2024. Historical evaluation used repeated observations from the same households. The retrospective period was previously examined and is not an independent future-period holdout.

### Published Dataset

The prepared electricity forecasting dataset contains 76,149 records and 20 columns, derived from the RECON-SL residential electricity consumption dataset.

- [Prepared dataset and data card on Kaggle](https://www.kaggle.com/datasets/sanindusandeepa/sri-lankan-household-electricity-forecasting/data)
- [Original RECON-SL dataset](https://zenodo.org/records/15023048)
- License: Creative Commons Attribution 4.0 International (CC BY 4.0).
