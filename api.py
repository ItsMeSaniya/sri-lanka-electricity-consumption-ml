"""WattAhead LK API and single-server frontend delivery."""

import json
import math
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from predict import load_model, predict

app = FastAPI(title="WattAhead LK", docs_url=None, redoc_url=None)


class ForecastRequest(BaseModel):
    target_month: int = Field(ge=1, le=12)
    target_year: int = Field(ge=2000, le=2100)
    readings: list[float] = Field(min_length=6, max_length=6)

    @field_validator("readings", mode="before")
    @classmethod
    def validate_readings(cls, readings):
        if not isinstance(readings, list) or len(readings) != 6:
            raise ValueError("Enter exactly six monthly readings.")
        for value in readings:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Readings must be numeric values.")
            if not math.isfinite(value) or value < 0:
                raise ValueError("Readings must be finite and nonnegative.")
        return readings


@lru_cache(maxsize=1)
def model_bundle():
    return load_model()


@lru_cache(maxsize=1)
def aggregate_files():
    def read_json(name):
        return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))

    def read_csv(name):
        frame = pd.read_csv(ROOT / "reports" / name)
        return frame.astype(object).where(frame.notna(), None).to_dict(orient="records")

    return {"improvement": read_json("improvement_metrics.json"),
            "original": read_json("metrics.json"),
            "comparison": read_csv("improvement_results.csv"),
            "folds": read_csv("improvement_fold_results.csv"),
            "monthly": read_csv("improvement_retrospective_monthly.csv")}


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/predict")
def forecast(request: ForecastRequest):
    target = pd.Period(f"{request.target_year}-{request.target_month:02d}", freq="M")
    latest = target - 1
    if latest >= pd.Period(datetime.now(ZoneInfo("Asia/Colombo")).date(), freq="M"):
        raise HTTPException(status_code=422, detail="The latest historical month must be complete.")
    try:
        model, metadata = model_bundle()
        result = predict(request.readings, latest, model, metadata)
    except (ValueError, OSError, KeyError) as error:
        raise HTTPException(status_code=500, detail="The saved model could not produce a prediction.") from error
    warnings = []
    if target > pd.Period("2024-10", freq="M") or target < pd.Period("2024-05", freq="M"):
        warnings.append("Accuracy for this forecast month has not been established by the retrospective evaluation.")
    if max(request.readings) > 3025:
        warnings.append("A reading exceeds the observed source range of 0–3,025 reported units; it was not clipped.")
    return {**result, "target_month_number": target.month, "target_year": target.year,
            "historical_months": [str(month) for month in pd.period_range(target - 6, latest, freq="M")],
            "warnings": warnings,
            "limitations": "Reported monthly consumption units; source kW/kWh label unresolved. No bill cost estimate."}


@app.get("/api/metrics")
def metrics():
    return aggregate_files()


@app.get("/api/project-info")
def project_info():
    return {"name": "WattAhead LK", "student": "Dahemneth W.M.S.S - 224031A",
            "course": "CM4371 — Machine Learning & Pattern Recognition",
            "raw_rows": 101575, "households": 4063, "source_period": ["2022-10", "2024-10"],
            "eligible_six_month_rows": 76149, "final_training_rows": 52105,
            "dataset_url": "https://zenodo.org/records/15023048",
            "repository_url": "https://github.com/LIRNEasia/SL_electricity_consumption",
            "doi": "https://doi.org/10.21227/n1dk-q860",
            "license_url": "https://creativecommons.org/licenses/by/4.0/"}


DIST = ROOT / "frontend/dist"


@app.get("/{path:path}", include_in_schema=False)
def frontend(path: str):
    if path.startswith("api/"):
        raise HTTPException(status_code=404, detail="Unknown API route")
    if not DIST.is_dir():
        raise HTTPException(status_code=404, detail="Build frontend first: npm run build")
    file = (DIST / path).resolve()
    if file.is_file() and file.is_relative_to(DIST.resolve()):
        return FileResponse(file)
    if "." in Path(path).name:
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(DIST / "index.html")
