"""FastAPI backend + web page for the repeat-purchase model.

    uvicorn main:app --reload        # then open http://127.0.0.1:8000
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from repeat_purchase.config import DATA_DIR, DECISION_THRESHOLD, INPUT_COLUMNS
from repeat_purchase.explain import contributions
from repeat_purchase.predict import read_customers, score
from repeat_purchase.serve import get_model, summary

WEB = Path(__file__).resolve().parent / "web"
MAX_ROWS = 5000

app = FastAPI(title="Repeat-Purchase Predictor", docs_url="/docs")


class Customer(BaseModel):
    age: int = Field(ge=18, le=100)
    gender: Literal["Male", "Female"]
    city_tier: Literal["Tier-1", "Tier-2", "Tier-3"]
    channel: Literal["In-store", "Online", "Both"]
    membership: Literal["None", "Silver", "Gold"]
    visits_per_month: float = Field(ge=0, le=60)
    avg_basket_value: float = Field(ge=0, le=1_000_000)
    days_since_last_purchase: int = Field(ge=1, le=180)
    discount_usage_pct: float = Field(ge=0, le=100)
    satisfaction_rating: int = Field(ge=1, le=5)
    complaints_last_6m: int = Field(ge=0, le=50)


def _threshold(t: float | None) -> float:
    t = DECISION_THRESHOLD if t is None else t
    if not 0.01 <= t <= 0.99:
        raise HTTPException(422, "threshold must be between 0.01 and 0.99")
    return t


def _rows(scored: pd.DataFrame) -> list[dict]:
    cols = [c for c in ["customer_id", *INPUT_COLUMNS] if c in scored.columns] + \
           ["repeat_probability", "will_repeat", "recommended_action"]
    return scored[cols].astype(object).where(scored[cols].notna(), None).to_dict("records")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/summary")
def model_summary():
    s = summary() or {}
    return {
        "threshold": DECISION_THRESHOLD,
        "final": s.get("final"),
        "results": s.get("results", []),
        "n_train": s.get("n_train"),
        "n_test": s.get("n_test"),
        "positive_rate": s.get("positive_rate"),
    }


@app.post("/api/predict")
def predict(customer: Customer, threshold: float | None = None):
    t = _threshold(threshold)
    df = pd.DataFrame([customer.model_dump()])
    model = get_model()
    row = score(df, model, threshold=t).iloc[0]
    drivers = contributions(model, df).head(6)
    return {
        "repeat_probability": float(row["repeat_probability"]),
        "will_repeat": bool(row["will_repeat"]),
        "recommended_action": row["recommended_action"],
        "threshold": t,
        "drivers": [
            {"label": d.label, "contribution": round(float(d.contribution), 4)}
            for d in drivers.itertuples()
        ],
    }


@app.get("/api/sample")
def sample(threshold: float | None = None):
    df = read_customers(DATA_DIR / "sample_customers.csv")
    return {"rows": _rows(score(df, get_model(), threshold=_threshold(threshold)))}


@app.post("/api/score-csv")
async def score_csv(file: UploadFile = File(...), threshold: float | None = None):
    raw = await file.read()
    if len(raw) > 2_000_000:
        raise HTTPException(413, "CSV is larger than 2 MB")
    try:
        df = read_customers(io.BytesIO(raw))
    except Exception:
        raise HTTPException(400, "Could not read that file as CSV")
    if len(df) > MAX_ROWS:
        raise HTTPException(413, f"CSV has more than {MAX_ROWS} rows")
    try:
        scored = score(df, get_model(), threshold=_threshold(threshold))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"rows": _rows(scored)}
