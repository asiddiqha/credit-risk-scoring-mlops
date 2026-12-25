"""API contract, privacy policy, leakage-safe features and credit metrics. Runs on the synthetic data."""
import json
import os

os.environ.setdefault("DATA_SOURCE", "synthetic")

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app as api
import config as cfg
from src import data_prep as dp
from src import evaluate as ev
from src import features as fe
from src.woe import information_value

client = TestClient(api.app)
SAMPLES = json.loads((cfg.DATA_DIR / "sample_customers.json").read_text())


def test_health():
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_score_sample_customer_and_identifiers_removed():
    r = client.post("/score", json=SAMPLES[0]["payload"])
    assert r.status_code == 200
    j = r.json()
    assert 0 < j["probability_of_default"] < 1
    assert j["decision"] in {"approve", "refer", "decline"}
    assert len(j["reasons"]) == 5
    assert {"feature_20", "feature_24"} <= set(j["identifier_fields_removed"])   # fake PAN and email dropped


def test_more_risk_signals_raise_risk():
    base = SAMPLES[1]["payload"]
    worse = json.loads(json.dumps(base))
    d = pd.to_datetime(base["application_date"], format=cfg.DATE_FORMAT)
    worse["enquiries"] += [{"enquiry_dt": (d - pd.Timedelta(days=i + 2)).strftime(cfg.DATE_FORMAT), "enq_purpose": 5, "enq_amt": 300000} for i in range(8)]
    p0 = client.post("/score", json=base).json()["probability_of_default"]
    p1 = client.post("/score", json=worse).json()["probability_of_default"]
    assert p1 >= p0


def test_customer_without_bureau_history():
    r = client.post("/score", json={"application_date": "15-Nov-15", "application": {}, "accounts": [], "enquiries": []})
    assert r.status_code == 200


def test_bad_payload_rejected():
    assert client.post("/score", json={"application_date": "2015-11-15"}).status_code == 422
    assert client.post("/score", json={"accounts": []}).status_code == 422


def test_batch_endpoint():
    ref = pd.read_csv(cfg.ARTIFACT_DIR / "reference_sample.csv").head(20)
    r = client.post("/score/batch", json={"customers": json.loads(ref.to_json(orient="records"))})
    assert r.status_code == 200 and r.json()["n"] == 20


def test_payment_history_parser():
    assert fe.parse_history('"""000030XXXSTD"""', None) == [0, 30, None, 0]
    assert fe.parse_history("SUB", "090") == [fe.SEVERE_DPD, 90]


def test_features_ignore_records_after_application():
    app_dates = pd.Series({1: pd.Timestamp("2015-06-01")})
    enq = pd.DataFrame({cfg.ID_COL: [1, 1], "enquiry_dt": pd.to_datetime(["2015-05-20", "2015-07-01"]),
                        "enq_purpose": [10, 10], "enq_amt": [1e5, 1e5]})
    f = fe.enquiry_features(enq, app_dates)
    assert f.loc[1, "enq_n"] == 1 and f.loc[1, "enq_last_30d"] == 1


def test_privacy_screen_catches_identifiers():
    demo = pd.DataFrame({"feature_a": ["ABCDE1234F"] * 50, "feature_b": ["12-Mar-85"] * 50,
                         "feature_c": ["@example.com"] * 50, "feature_d": [560042.0] * 50, "feature_e": ["Platinum"] * 50})
    found = dp.privacy_screen(demo)
    assert set(found) == {"feature_a", "feature_b", "feature_c", "feature_d"}


def test_score_scaling_convention():
    assert ev.prob_to_score([1 / 51])[0] == cfg.SCORE_BASE                       # 50:1 odds -> 600
    assert ev.prob_to_score([1 / 101])[0] == cfg.SCORE_BASE + cfg.SCORE_PDO      # double the odds -> +20


def test_gini_ks_deciles():
    rng = np.random.default_rng(0)
    y = rng.random(5000) < 0.05
    p = np.where(y, rng.beta(3, 5, 5000), rng.beta(2, 6, 5000))
    assert 0 < ev.gini(y, p) < 1 and 0 < ev.ks_statistic(y, p) < 1
    t = ev.decile_table(y, p)
    assert t["customers"].sum() == 5000 and t.iloc[0]["decile"] == 10
    assert abs(ev.gini(y, rng.random(5000))) < 0.1


def test_information_value_orders_signal():
    rng = np.random.default_rng(1)
    y = rng.random(4000) < 0.1
    df = pd.DataFrame({"signal": y * 2.0 + rng.normal(0, 1, 4000), "noise": rng.normal(0, 1, 4000)})
    iv = information_value(df, ["signal", "noise"], y)
    assert iv.loc["signal", "iv"] > 0.3 > iv.loc["noise", "iv"]
