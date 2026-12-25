"""Customer-level features from bureau accounts and enquiries, built only from data dated
before each customer's application date.

Payment history strings hold one 3-character code per month, most recent month first
(paymenthistory1 then the older paymenthistory2):
  000 / STD          current that month
  030, 060, 090, ... days past due (DPD) that month
  XXX                nothing reported (unknown, not "0 DPD")
  SUB, DBT, LSS, SMA asset-classification codes (sub-standard, doubtful, loss, special mention);
                     treated as severe delinquency (180 DPD equivalent)
"""
import numpy as np
import pandas as pd

import config as cfg

SEVERE_DPD = 180


def parse_history(*strings):
    """-> list of monthly DPD values, most recent first; None for months with nothing reported."""
    out = []
    for s in strings:
        if not isinstance(s, str):
            continue
        s = s.strip().strip('"')
        for i in range(0, len(s) - 2, 3):
            c = s[i:i + 3]
            if c == "XXX":
                out.append(None)
            elif c == "STD":
                out.append(0)
            elif c.isdigit():
                out.append(int(c))
            elif c in cfg.SEVERE_STATUS_CODES:
                out.append(SEVERE_DPD)
            else:
                out.append(None)
    return out


def account_history_features(ph1, ph2):
    hist = parse_history(ph1, ph2)
    vals = [v for v in hist if v is not None]
    n, rep = len(hist), len(vals)
    first30 = next((i for i, v in enumerate(hist) if v is not None and v >= 30), None)
    recent = lambda k, t: int(any(v is not None and v >= t for v in hist[:k]))
    return (n, rep,
            max(vals) if vals else np.nan,
            float(np.mean(vals)) if vals else np.nan,
            sum(v >= 30 for v in vals), sum(v >= 60 for v in vals), sum(v >= 90 for v in vals),
            int(any(v >= SEVERE_DPD for v in vals)),
            first30 if first30 is not None else np.nan,
            recent(3, 1), recent(6, 30), recent(12, 30))


HIST_COLS = ["ph_months", "ph_reported", "ph_max_dpd", "ph_avg_dpd", "ph_n30", "ph_n60", "ph_n90",
             "ph_severe", "ph_months_since_30", "ph_late_last3", "ph_30_last6", "ph_30_last12"]


def account_features(acc, app_dates):
    """acc: account rows (dates parsed). app_dates: Series customer_no -> application date."""
    a = acc.copy()
    for c in ("high_credit_amt", "cur_balance_amt", "amt_past_due", "creditlimit", "acct_type", "owner_indic"):
        a[c] = pd.to_numeric(a[c], errors="coerce")
    a["app"] = a[cfg.ID_COL].map(app_dates)
    a = a[(a["opened_dt"].isna()) | (a["opened_dt"] <= a["app"])]           # nothing after the application
    h = pd.DataFrame([account_history_features(x, y) for x, y in zip(a["paymenthistory1"], a["paymenthistory2"])],
                     columns=HIST_COLS, index=a.index)
    a = pd.concat([a, h], axis=1)
    months = lambda d: (a["app"] - d).dt.days / 30.44
    a["age_m"] = months(a["opened_dt"])
    a["since_pay_m"] = months(a["last_paymt_dt"])
    a["is_open"] = a["closed_dt"].isna().astype(int)
    a["is_card"] = (a["acct_type"] == 10).astype(int)
    a["card_limit"] = np.where(a["is_card"] == 1, a["creditlimit"].fillna(a["high_credit_amt"]), np.nan)
    a["card_balance"] = np.where(a["is_card"] == 1, a["cur_balance_amt"], np.nan)
    a["ever_30"] = (a["ph_n30"] > 0).astype(int)
    a["opened_6m"] = (a["age_m"] <= 6).astype(int)
    a["opened_12m"] = (a["age_m"] <= 12).astype(int)
    a["individual"] = (a["owner_indic"] == 1).astype(int)

    g = a.groupby(cfg.ID_COL)
    f = pd.DataFrame({
        "acc_n": g.size(),
        "acc_open_n": g["is_open"].sum(),
        "acc_open_share": g["is_open"].mean(),
        "acc_individual_share": g["individual"].mean(),
        "acc_opened_6m": g["opened_6m"].sum(),
        "acc_opened_12m": g["opened_12m"].sum(),
        "acc_oldest_m": g["age_m"].max(),
        "acc_newest_m": g["age_m"].min(),
        "acc_mean_age_m": g["age_m"].mean(),
        "months_since_last_payment": g["since_pay_m"].min(),
        "total_high_credit": g["high_credit_amt"].sum(min_count=1),
        "total_balance": g["cur_balance_amt"].sum(min_count=1),
        "total_overdue": g["amt_past_due"].sum(min_count=1).fillna(0),
        "card_n": g["is_card"].sum(),
        "card_limit_total": g["card_limit"].sum(min_count=1),
        "card_balance_total": g["card_balance"].sum(min_count=1),
        "dpd_max_ever": g["ph_max_dpd"].max(),
        "dpd_avg": g["ph_avg_dpd"].mean(),
        "dpd_months_30plus": g["ph_n30"].sum(),
        "dpd_months_60plus": g["ph_n60"].sum(),
        "dpd_months_90plus": g["ph_n90"].sum(),
        "accounts_ever_30plus": g["ever_30"].sum(),
        "any_severe_status": g["ph_severe"].max(),
        "months_since_last_30plus": g["ph_months_since_30"].min(),
        "late_last3m_accounts": g["ph_late_last3"].sum(),
        "dpd30_last6m_accounts": g["ph_30_last6"].sum(),
        "dpd30_last12m_accounts": g["ph_30_last12"].sum(),
        "history_months_reported": g["ph_reported"].sum(),
        "history_no_data_share": 1 - g["ph_reported"].sum() / g["ph_months"].sum().replace(0, np.nan),
    })
    for code, name in cfg.ACCOUNT_TYPES.items():
        f[f"n_{name}"] = a[a["acct_type"] == code].groupby(cfg.ID_COL).size()
    f["card_utilisation"] = (f["card_balance_total"] / f["card_limit_total"].replace(0, np.nan)).clip(upper=5)
    f["balance_to_high_credit"] = (f["total_balance"] / f["total_high_credit"].replace(0, np.nan)).clip(upper=5)
    f["delinquent_month_share"] = f["dpd_months_30plus"] / f["history_months_reported"].replace(0, np.nan)
    type_cols = [f"n_{n}" for n in cfg.ACCOUNT_TYPES.values()]
    f[type_cols] = f[type_cols].fillna(0)
    return f


def enquiry_features(enq, app_dates):
    e = enq.copy()
    for c in ("enq_amt", "enq_purpose"):
        e[c] = pd.to_numeric(e[c], errors="coerce")
    e["app"] = e[cfg.ID_COL].map(app_dates)
    e = e[e["enquiry_dt"] <= e["app"]]
    e["days_before"] = (e["app"] - e["enquiry_dt"]).dt.days
    g = e.groupby(cfg.ID_COL)
    f = pd.DataFrame({"enq_n": g.size(),
                      "enq_days_since_last": g["days_before"].min(),
                      "enq_amount_mean": g["enq_amt"].mean(),
                      "enq_amount_max": g["enq_amt"].max(),
                      "enq_purposes_distinct": g["enq_purpose"].nunique()})
    for d in (30, 90, 180, 365):
        f[f"enq_last_{d}d"] = e[e["days_before"] <= d].groupby(cfg.ID_COL).size()
    f["enq_card_last_365d"] = e[(e["days_before"] <= 365) & (e["enq_purpose"] == 10)].groupby(cfg.ID_COL).size()
    f["enq_personal_loan_last_365d"] = e[(e["days_before"] <= 365) & (e["enq_purpose"] == 5)].groupby(cfg.ID_COL).size()
    cnt = [c for c in f.columns if c.startswith("enq_last") or c.endswith("_365d") or c == "enq_n"]
    f[cnt] = f[cnt].fillna(0)
    return f



class ColumnSubset:
    """Keep a fixed list of columns from a pandas matrix (used after the preprocessor)."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X if self.columns is None else X[[c for c in self.columns if c in X.columns]]

    def get_params(self, deep=True):
        return {"columns": self.columns}

    def set_params(self, **p):
        self.columns = p.get("columns", self.columns)
        return self
