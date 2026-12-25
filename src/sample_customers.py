"""Pick demo customers from the SYNTHETIC tables and save them as API payloads (data/sample_customers.json).

Used by the Streamlit app, the tests and the CI smoke test. Every value here is synthetic; the
fake identifier fields are kept on purpose to show that the API drops them on arrival.
"""
import json

import numpy as np
import pandas as pd

import config as cfg
from src import data_prep as dp

OUT = cfg.DATA_DIR / "sample_customers.json"
ACC_KEYS = ["acct_type", "owner_indic", "opened_dt", "last_paymt_dt", "closed_dt", "reporting_dt", "high_credit_amt",
            "cur_balance_amt", "amt_past_due", "creditlimit", "cashlimit", "rateofinterest", "actualpaymentamount",
            "paymenthistory1", "paymenthistory2"]


def _clean(v):
    if isinstance(v, pd.Timestamp):
        return v.strftime(cfg.DATE_FORMAT)
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NaT:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def build(n=40, seed=7):
    demo, acc, enq = dp.load_tables("synthetic")
    rng = np.random.default_rng(seed)
    has = demo[demo[cfg.ID_COL].isin(acc[cfg.ID_COL])]
    pick = pd.concat([has[has[cfg.TARGET] == 1].sample(n // 4, random_state=seed),
                      has[has[cfg.TARGET] == 0].sample(n - n // 4, random_state=seed)]).sample(frac=1, random_state=seed)
    keep_fake = ["feature_20", "feature_24"]   # two fake identifiers, to show they are ignored
    app_cols = [c for c in demo.columns if c.startswith("feature_") and (c not in cfg.DIRECT_IDENTIFIERS or c in keep_fake)]
    out = []
    for i, (_, r) in enumerate(pick.iterrows(), 1):
        cid = r[cfg.ID_COL]
        a = acc[acc[cfg.ID_COL] == cid][ACC_KEYS]
        e = enq[enq[cfg.ID_COL] == cid][["enquiry_dt", "enq_purpose", "enq_amt"]].dropna(subset=["enquiry_dt"])
        out.append({"label": f"Customer {i:02d}",
                    "payload": {"application_date": r[cfg.APP_DATE].strftime(cfg.DATE_FORMAT),
                                "application": {c: _clean(r[c]) for c in app_cols},
                                "accounts": [{k: _clean(v) for k, v in row.items()} for row in a.to_dict("records")],
                                "enquiries": [{k: _clean(v) for k, v in row.items()} for row in e.to_dict("records")]}})
    OUT.write_text(json.dumps(out))
    return out


if __name__ == "__main__":
    print(len(build()), "sample customers ->", OUT)
