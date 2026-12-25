"""Load the three tables, enforce the privacy policy, build one row per customer, split.

The privacy screen re-checks every demographic column by value (not by name), so a new or
renamed identifier column is caught even if config.py does not list it yet.
"""
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

import config as cfg
from src import features as fe

ACC_DATES = ["dt_opened", "upload_dt", "opened_dt", "last_paymt_dt", "closed_dt", "reporting_dt", "paymt_str_dt", "paymt_end_dt"]
ACC_NUMERIC = ["high_credit_amt", "cur_balance_amt", "amt_past_due", "creditlimit", "cashlimit", "rateofinterest", "actualpaymentamount"]


def _files(source=None):
    source = source or cfg.DATA_SOURCE
    if source == "real":
        return {t: cfg.RAW_DIR / f"Cust_{t}.csv" for t in ("Demographics", "Account", "Enquiry")}
    return {t: cfg.SYNTHETIC_DIR / f"Cust_{t}.csv.gz" for t in ("Demographics", "Account", "Enquiry")}


def _date(s):
    return pd.to_datetime(s, format=cfg.DATE_FORMAT, errors="coerce")


def load_tables(source=None):
    f = _files(source)
    demo = pd.read_csv(f["Demographics"], low_memory=False)
    acc = pd.read_csv(f["Account"], low_memory=False, on_bad_lines="skip")
    enq = pd.read_csv(f["Enquiry"], low_memory=False)
    acc = acc.drop_duplicates()
    for c in ACC_DATES:
        acc[c] = _date(acc[c])
    for c in ACC_NUMERIC + ["acct_type", "owner_indic"]:
        acc[c] = pd.to_numeric(acc[c], errors="coerce")
    for c in ("dt_opened", "upload_dt", "enquiry_dt"):
        enq[c] = _date(enq[c])
    enq["enq_amt"] = pd.to_numeric(enq["enq_amt"], errors="coerce")
    enq["enq_purpose"] = pd.to_numeric(enq["enq_purpose"], errors="coerce")
    demo[cfg.APP_DATE] = _date(demo["dt_opened"])
    return demo, acc, enq


# ------------------------------------------------------------------ privacy
PATTERNS = {
    "email address": r"[^@\s]*@[^@\s]+",   # some columns keep only the domain part
    "PAN number pattern": r"[A-Z]{5}[0-9X]{4}[A-Z]",
    "phone number pattern": r"\d{2,6}X{3,8}\d{0,4}|[6-9]\d{9}",
    "date of birth pattern": r"\d{1,2}-[A-Za-z]{3}-\d{2,4}|\d{4}-\d{2}-\d{2}",
    "6-digit PIN code (text)": r"\d{6}",
}


def privacy_screen(demo, min_share=0.2):
    """Value-level scan of every feature_* column. Returns {column: reason}. Never returns values."""
    found = {}
    for c in [c for c in demo.columns if c.startswith("feature_")]:
        s = demo[c].dropna().astype(str).str.strip()
        if s.empty:
            continue
        s = s.sample(min(3000, len(s)), random_state=0)
        for reason, pat in PATTERNS.items():
            if s.str.fullmatch(pat).mean() > min_share:
                found[c] = reason
                break
        else:
            num = pd.to_numeric(s, errors="coerce")
            if num.notna().mean() > 0.9 and num.between(110000, 999999).mean() > 0.8 and (num % 1 == 0).all():
                found[c] = "6-digit PIN code (numeric)"
    return found


def clean_demographics(demo):
    """Apply the privacy policy, generalise quasi-identifiers, drop unusable columns."""
    d = demo.drop(columns=[c for c in cfg.DIRECT_IDENTIFIERS if c in demo.columns])
    for c in cfg.PINCODE_COLUMNS:                                   # PIN -> 2-digit postal zone
        pin = pd.to_numeric(d[c], errors="coerce")
        d[c + "_zone"] = (pin // 10000).where(pin >= 110000).astype("Int64").astype(str).replace("<NA>", "missing")
        d = d.drop(columns=c)
    for c in cfg.YEAR_FRAGMENT_COLUMNS:
        d[c + "_year"] = pd.to_numeric(d[c].astype(str).str[:4], errors="coerce").where(lambda x: x.between(1950, 2016))
        d = d.drop(columns=c)
    d = d.drop(columns=[c for c in cfg.UNUSABLE_COLUMNS if c in d.columns])
    return d.drop(columns=[c for c in ("dt_opened", "entry_time") if c in d.columns])


# ------------------------------------------------------------------ customer table
def build_customer_table(source=None, cache=True):
    cache_file = (cfg.DATA_DIR / ("processed_real" if (source or cfg.DATA_SOURCE) == "real" else "processed")) / "customers.parquet"
    if cache and cache_file.exists():
        return pd.read_parquet(cache_file)
    demo, acc, enq = load_tables(source)
    unexpected = set(privacy_screen(demo)) - set(cfg.DIRECT_IDENTIFIERS) - set(cfg.PINCODE_COLUMNS) - set(cfg.UNUSABLE_COLUMNS)
    if unexpected:
        raise ValueError(f"Privacy screen found identifier-like columns not covered by the policy: {sorted(unexpected)}")
    d = clean_demographics(demo)
    app_dates = d.set_index(cfg.ID_COL)[cfg.APP_DATE]
    af = fe.account_features(acc, app_dates)
    ef = fe.enquiry_features(enq, app_dates)
    t = d.set_index(cfg.ID_COL).join(af).join(ef)
    t["has_bureau_history"] = t["acc_n"].notna().astype(int)
    for c in ["acc_n", "acc_open_n", "card_n", "enq_n"] + [c for c in t.columns if c.startswith("enq_last") or c.endswith("_365d")]:
        t[c] = t[c].fillna(0)
    t = t.reset_index()
    if cache:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        t.to_parquet(cache_file, index=False)
    return t


def feature_columns(t):
    drop = {cfg.ID_COL, cfg.TARGET, cfg.APP_DATE}
    cols = [c for c in t.columns if c not in drop]
    cat = [c for c in cols if not pd.api.types.is_numeric_dtype(t[c])]
    mid = [c for c in cat if c in cfg.MID_CARD_CATEGORICAL]
    low = [c for c in cat if c not in mid]
    num = [c for c in cols if c not in cat]
    return num, low, mid


def get_splits(t=None):
    """Development window (Apr-Oct 2015) and out-of-time test (Nov-Dec 2015)."""
    t = build_customer_table() if t is None else t
    oot_mask = t[cfg.APP_DATE] >= pd.Timestamp(cfg.OOT_START)
    return {"development": t[~oot_mask], "oot": t[oot_mask]}


def xy(df, cols):
    return df[cols], df[cfg.TARGET].astype(int)


def signed_log(x):
    """sign(x) * log1p(|x|): tames heavy-tailed amounts for linear models."""
    return np.sign(x) * np.log1p(np.abs(x))


def build_preprocessor(num, low, mid, linear=False):
    """Raw customer columns -> model matrix. Fitted inside each model Pipeline on training rows only."""
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=linear))]
    if linear:
        num_steps += [("log", FunctionTransformer(signed_log, feature_names_out="one-to-one")), ("scale", StandardScaler())]
    low_steps = [("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                 ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False))]
    mid_steps = [("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                 ("target", TargetEncoder(cv=5, random_state=cfg.RANDOM_STATE))]
    return ColumnTransformer([("num", Pipeline(num_steps), num),
                              ("cat", Pipeline(low_steps), low),
                              ("te", Pipeline(mid_steps), mid)],
                             verbose_feature_names_out=False).set_output(transform="pandas")
