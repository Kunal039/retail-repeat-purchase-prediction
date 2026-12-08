"""Tests for the FastAPI web app (main.py)."""
import io

import pytest

from repeat_purchase import serve

TestClient = pytest.importorskip("fastapi.testclient").TestClient

LOYAL = {"age": 34, "gender": "Female", "city_tier": "Tier-1", "channel": "Both", "membership": "Gold",
         "visits_per_month": 6, "avg_basket_value": 2200, "days_since_last_purchase": 6,
         "discount_usage_pct": 30, "satisfaction_rating": 5, "complaints_last_6m": 0}
DRIFTING = {**LOYAL, "membership": "None", "channel": "In-store", "visits_per_month": 0.8,
            "days_since_last_purchase": 140, "satisfaction_rating": 2, "complaints_last_6m": 2}


@pytest.fixture(scope="module")
def client():
    import main
    return TestClient(main.app)


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "Repeat-Purchase" in r.text


def test_refit_model_matches_reported_scores():
    from sklearn.metrics import recall_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    from repeat_purchase.config import FEATURES, SEED, TARGET
    from repeat_purchase.data import CustomerDataGenerator, clean, engineer

    model = serve.fit_final_model()
    df = engineer(clean(CustomerDataGenerator(5000, SEED).generate())[0])
    _, Xte, _, yte = train_test_split(df[FEATURES], df[TARGET], test_size=0.2, stratify=df[TARGET], random_state=SEED)
    assert roc_auc_score(yte, model.predict_proba(Xte)[:, 1]) > 0.78
    assert recall_score(yte, model.predict(Xte)) > 0.7


def test_predict_orders_customers_sensibly(client):
    loyal = client.post("/api/predict", json=LOYAL).json()
    drifting = client.post("/api/predict", json=DRIFTING).json()
    assert 0 <= drifting["repeat_probability"] < loyal["repeat_probability"] <= 1
    assert loyal["will_repeat"] and not drifting["will_repeat"]
    assert loyal["drivers"] and {"label", "contribution"} <= loyal["drivers"][0].keys()


def test_predict_threshold_changes_decision(client):
    p = client.post("/api/predict", json=DRIFTING).json()["repeat_probability"]
    low = client.post(f"/api/predict?threshold={max(0.01, round(p - 0.005, 3))}", json=DRIFTING).json()
    assert low["will_repeat"]


def test_predict_rejects_bad_input(client):
    assert client.post("/api/predict", json={**LOYAL, "membership": "Platinum"}).status_code == 422
    assert client.post("/api/predict", json={**LOYAL, "days_since_last_purchase": 500}).status_code == 422
    assert client.post("/api/predict?threshold=2", json=LOYAL).status_code == 422


def test_sample_and_csv_scoring(client):
    rows = client.get("/api/sample").json()["rows"]
    assert rows and all(0 <= r["repeat_probability"] <= 1 for r in rows)
    with open("data/sample_customers.csv", "rb") as f:
        up = client.post("/api/score-csv", files={"file": ("c.csv", f, "text/csv")}).json()["rows"]
    assert [r["repeat_probability"] for r in up] == [r["repeat_probability"] for r in rows]


def test_csv_missing_columns_is_a_clear_error(client):
    bad = io.BytesIO(b"age,gender\n30,Male\n")
    r = client.post("/api/score-csv", files={"file": ("bad.csv", bad, "text/csv")})
    assert r.status_code == 400 and "missing" in r.json()["detail"]


def test_summary(client):
    s = client.get("/api/summary").json()
    assert s["final"]["Recall"] > 0.7 and len(s["results"]) == 7


def test_none_membership_is_not_read_as_missing(client):
    from repeat_purchase.config import DATA_DIR
    from repeat_purchase.predict import read_customers
    assert read_customers(DATA_DIR / "sample_customers.csv")["membership"].isna().sum() == 0
    rows = client.get("/api/sample").json()["rows"]
    assert "None" in [r["membership"] for r in rows]
