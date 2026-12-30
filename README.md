# Sri Lankan Household Electricity Consumption Prediction

CM4371 — Machine Learning & Pattern Recognition  
Dahemneth W.M.S.S - 224031A

This project studies one-month-ahead household electricity consumption prediction using three preceding monthly readings from the Sri Lankan RECON-SL dataset. The monthly records cover 4,063 LECO households from October 2022 to October 2024. The data are available from [LIRNEasia's repository](https://github.com/LIRNEasia/SL_electricity_consumption) and [Zenodo](https://zenodo.org/records/15023048) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit: Algama et al., *Residential Electricity Consumption: Dataset Combining Multi-round Longitudinal Surveys and Energy Provider Data* (2025), https://doi.org/10.21227/n1dk-q860; LIRNEasia and LECO. The local prepared data contain parsed numbers and lagged features; source values were not converted.

Run `python -m pip install -r requirements.txt`, then `python src/data_prep.py` if local raw data need preparation. Run `python src/train_model.py` for the documented experiment and `python -m unittest discover -s tests -v` for tests. The saved CatBoost model can be loaded without retraining. Raw and processed household records are excluded from Git.

See [data preparation](reports/data_preparation.md) and [model training](reports/model_training.md) for methods and results. Persistence had lower test MAE than CatBoost (19.402 versus 20.568 reported units). The source's kW/kWh label is unresolved, and the historical evaluation does not demonstrate accuracy beyond October 2024.
