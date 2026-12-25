"""FastAPI scoring service for credit card customers.

POST /score takes the RAW inputs a bank would have at application time (application fields plus
bureau accounts and enquiries), runs exactly the same privacy policy and feature engineering as
training, and returns the probability of default, a scorecard score, a decision band and the
main reasons. Identifier fields (PAN, dates of birth, phone, email, PIN codes...) are dropped on
arrival and never reach the model.
"""
import json
import logging
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

import config as cfg
from src import data_prep as dp
from src import evaluate as ev
from src import explain
from src import features as fe

app = FastAPI(title="Credit Risk Scoring", version="1.0",
              description="Ranks credit card customers by risk of going 30+ days past due, with a scorecard score, decision band and reasons.")
log = logging.getLogger("scoring")
PRED_LOG = cfg.ARTIFACT_DIR / "predictions.log"


@lru_cache
def _load():
    try:
        model = joblib.load(cfg.ARTIFACT_DIR / "best_model.pkl")
        metrics = json.loads((cfg.ARTIFACT_DIR / "metrics.json").read_text())
        schema = json.loads((cfg.ARTIFACT_DIR / "input_schema.json").read_text())
        return model, metrics, schema
    except FileNotFoundError:
        return None, None, None


class Account(BaseModel):
    acct_type: Optional[int] = None
    owner_indic: Optional[int] = 1
    opened_dt: Optional[str] = None
    last_paymt_dt: Optional[str] = None
    closed_dt: Optional[str] = None
    reporting_dt: Optional[str] = None
    high_credit_amt: Optional[float] = None
    cur_balance_amt: Optional[float] = None
    amt_past_due: Optional[float] = None
    creditlimit: Optional[float] = None
    cashlimit: Optional[float] = None
    rateofinterest: Optional[float] = None
    actualpaymentamount: Optional[float] = None
    paymenthistory1: Optional[str] = None
    paymenthistory2: Optional[str] = None


class Enquiry(BaseModel):
    enquiry_dt: str
    enq_purpose: Optional[int] = None
    enq_amt: Optional[float] = None


class Application(BaseModel):
    application_date: str = Field(..., examples=["15-Nov-15"], description="dd-Mon-yy")
    application: dict[str, Any] = Field(default_factory=dict, description="feature_* application fields")
    accounts: list[Account] = Field(default_factory=list)
    enquiries: list[Enquiry] = Field(default_factory=list)

    @field_validator("application_date")
    @classmethod
    def _valid_date(cls, v):
        datetime.strptime(v, cfg.DATE_FORMAT)
        return v


def customer_row(a: Application):
    """Raw application -> one customer row with the training feature columns."""
    app_date = pd.to_datetime(a.application_date, format=cfg.DATE_FORMAT)
    demo = pd.DataFrame([{cfg.ID_COL: 0, **a.application}])
    dropped = sorted(set(demo.columns) & (set(cfg.DIRECT_IDENTIFIERS) | set(cfg.PINCODE_COLUMNS)))
    for c in cfg.PINCODE_COLUMNS + cfg.YEAR_FRAGMENT_COLUMNS:
        if c not in demo:
            demo[c] = np.nan
    d = dp.clean_demographics(demo).set_index(cfg.ID_COL)
    dates = pd.Series({0: app_date})
    acc = pd.DataFrame([x.model_dump() for x in a.accounts] or [{}], columns=list(Account.model_fields))
    acc[cfg.ID_COL] = 0
    for c in ("opened_dt", "last_paymt_dt", "closed_dt", "reporting_dt"):
        acc[c] = pd.to_datetime(acc[c], format=cfg.DATE_FORMAT, errors="coerce")
    enq = pd.DataFrame([x.model_dump() for x in a.enquiries] or [{}], columns=list(Enquiry.model_fields))
    enq[cfg.ID_COL] = 0
    enq["enquiry_dt"] = pd.to_datetime(enq["enquiry_dt"], format=cfg.DATE_FORMAT, errors="coerce")
    row = d.join(fe.account_features(acc.dropna(subset=["acct_type"]), dates) if a.accounts else pd.DataFrame(index=d.index))
    row = row.join(fe.enquiry_features(enq.dropna(subset=["enquiry_dt"]), dates) if a.enquiries else pd.DataFrame(index=d.index))
    row["has_bureau_history"] = int(bool(a.accounts))
    return row.reset_index(drop=True), dropped


def score_frame(X):
    model, metrics, schema = _load()
    cols = schema["numeric"] + schema["categorical"] + schema["target_encoded"]
    X = X.reindex(columns=cols)
    for c in schema["numeric"]:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    for c in ("acc_n", "acc_open_n", "card_n", "enq_n", "has_bureau_history") + tuple(c for c in schema["numeric"] if c.startswith("enq_last") or c.endswith("_365d") or c.startswith("n_")):
        if c in X:
            X[c] = X[c].fillna(0)
    for c in schema["categorical"] + schema["target_encoded"]:
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    p = model.predict_proba(X)[:, 1]
    return X, p, ev.prob_to_score(p), metrics


def grade(score, cut):
    d = ev.decision(score, cut)
    return {"approve": "low risk", "refer": "medium risk", "decline": "high risk"}[d], d


def _log(entry):
    try:
        with open(PRED_LOG, "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")
    except OSError:
        pass


@app.get("/health")
def health():
    model, _, _ = _load()
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/model-info")
def model_info():
    _, m, _ = _load()
    if m is None:
        raise HTTPException(503, "Model artifacts not available")
    keys = ["data_source", "selected_model", "selection_metric", "development", "cv", "oot", "oot_gini_95ci", "benchmark_gini",
            "rank_order_breaks", "top_decile_bad_rate", "bottom_decile_bad_rate", "top3_decile_bad_capture",
            "score_psi_dev_vs_oot", "band_cutoffs", "bands_oot", "registered_version", "production_alias_version", "score_scaling"]
    return {k: m.get(k) for k in keys}


@app.post("/score")
def score(a: Application):
    model, _, _ = _load()
    if model is None:
        raise HTTPException(503, "Model artifacts not available")
    row, dropped = customer_row(a)
    X, p, s, m = score_frame(row)
    risk, decision = grade(int(s[0]), m["band_cutoffs"])
    out = {"probability_of_default": round(float(p[0]), 4), "score": int(s[0]), "risk_level": risk, "decision": decision,
           "band_cutoffs": m["band_cutoffs"], "reasons": explain.top_reasons(model, X, k=5),
           "key_facts": {k: (None if pd.isna(X.iloc[0][k]) else float(X.iloc[0][k])) for k in
                         ("acc_n", "card_utilisation", "dpd_max_ever", "dpd30_last12m_accounts", "enq_last_90d", "enq_last_365d") if k in X},
           "identifier_fields_removed": dropped}
    _log({"ts": datetime.now(timezone.utc).isoformat(), "endpoint": "/score", "pd": out["probability_of_default"],
          "score": out["score"], "decision": decision, "n_accounts": len(a.accounts), "n_enquiries": len(a.enquiries)})
    return out


class FeatureBatch(BaseModel):
    customers: list[dict[str, Any]] = Field(..., max_length=5000)


@app.post("/score/batch")
def score_batch(b: FeatureBatch):
    """Customer-level feature rows (as produced by the training pipeline) -> scores. For batch jobs."""
    model, _, _ = _load()
    if model is None:
        raise HTTPException(503, "Model artifacts not available")
    X, p, s, m = score_frame(pd.DataFrame(b.customers))
    res = [{"probability_of_default": round(float(pi), 4), "score": int(si), "decision": ev.decision(int(si), m["band_cutoffs"])} for pi, si in zip(p, s)]
    _log({"ts": datetime.now(timezone.utc).isoformat(), "endpoint": "/score/batch", "n": len(res)})
    return {"n": len(res), "results": res}
