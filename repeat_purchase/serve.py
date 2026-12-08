"""Load (or quickly rebuild) the final model for the web app.

The trained model file is not committed (models/*.joblib is ignored), so on a
fresh deploy the final pipeline is refit from the same reproducible data, split
and tuned parameters used by `python -m repeat_purchase.train`. Refitting one
Logistic Regression takes well under a second, unlike the full 7-model run.
"""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from .config import FEATURES, METRICS_DIR, MODEL_PATH, SEED, TARGET
from .data import CustomerDataGenerator, clean, engineer
from .models import make_pipeline

DEFAULT_PARAMS = {"model__C": 0.1, "model__class_weight": "balanced"}


@lru_cache(maxsize=1)
def summary() -> dict | None:
    path = METRICS_DIR / "summary.json"
    return json.loads(path.read_text()) if path.exists() else None


def final_params() -> dict:
    s = summary()
    return (s or {}).get("final", {}).get("best_params") or DEFAULT_PARAMS


def fit_final_model(n: int = 5000, seed: int = SEED):
    df = engineer(clean(CustomerDataGenerator(n, seed).generate())[0])
    X, y = df[FEATURES], df[TARGET]
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    model = make_pipeline(LogisticRegression(max_iter=2000))
    model.set_params(**final_params())
    return model.fit(Xtr, ytr)


@lru_cache(maxsize=1)
def get_model():
    """Use the saved model when it loads cleanly, otherwise refit it."""
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:  # e.g. saved with a different scikit-learn version
            pass
    return fit_final_model()
