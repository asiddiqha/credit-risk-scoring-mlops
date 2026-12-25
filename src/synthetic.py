"""Synthetic look-alike of the three tables, safe to publish.

The real demographics file still contains personal data (see the privacy screen), so the public
repo ships this synthetic version instead. It keeps the structure, formats, code tables and the
broad relationships with the target, but no synthetic customer corresponds to a real person:

  * Labels and application dates follow the real monthly bad-rate pattern.
  * Bureau accounts and enquiries are copied from two DIFFERENT randomly chosen real customers with
    the same label (so no synthetic customer carries one real person's full history), with dates
    re-anchored to the new application date and amounts jittered by about +-15%.
  * Each non-identifying demographic column is sampled independently from customers with the same
    label (rows are never copied), continuous values jittered.
  * Identifier columns are filled with fake values in the right FORMAT (random PAN-like codes,
    random dates of birth, masked phone numbers, example.com email domains, random PIN codes that
    keep only the real 2-digit postal-zone mix), so the privacy screen can be demonstrated.

Run: python -m src.synthetic   (needs data/raw; writes data/synthetic/*.csv.gz)
"""
import string

import numpy as np
import pandas as pd

import config as cfg
from src import data_prep as dp

FMT = cfg.DATE_FORMAT


def _fmt(d):
    return pd.to_datetime(d).dt.strftime(FMT).where(pd.notna(d), None)


def _fake_identifiers(n, rng, demo):
    L = np.array(list(string.ascii_uppercase))
    rand_letters = lambda k: ["".join(r) for r in L[rng.integers(0, 26, (n, k))]]
    pan = [a + f"{d:04d}" + b for a, d, b in zip(rand_letters(5), rng.integers(0, 10000, n), rand_letters(1))]
    dob = pd.Series(pd.to_datetime("1960-01-01") + pd.to_timedelta(rng.integers(0, 365 * 38, n), unit="D"))
    phone = [f"9{rng.integers(1000, 9999)}XXXX{rng.integers(10, 99)}" for _ in range(n)]
    email = rng.choice(["@mail.example.com", "@inbox.example.com", "@post.example.org", "@example.net"], n, p=[.55, .25, .12, .08])
    out = {"feature_2": _fmt(dob), "feature_21": _fmt(dob + pd.to_timedelta(rng.integers(-3, 3, n), unit="D")),
           "feature_53": _fmt(dob), "feature_54": _fmt(dob), "feature_20": pan, "feature_47": pan,
           "feature_22": phone, "feature_77": phone, "feature_24": email,
           "feature_45": np.where(rng.random(n) < 0.43, email, None),
           "feature_10": np.where(rng.random(n) < 0.002, "3.09E+11", None),
           "feature_49": np.where(rng.random(n) < 0.002, 309000000000.0, np.nan),
           "feature_38": np.where(rng.random(n) < 0.76, [f"Employer {k:05d}" for k in rng.integers(0, 6000, n)], None),
           "feature_17": np.where(rng.random(n) < 0.04, [f"note {k:03d}" for k in rng.integers(0, 300, n)], None)}
    for c in cfg.PINCODE_COLUMNS:                           # keep the real zone mix, random last 4 digits
        zone = pd.to_numeric(demo[c], errors="coerce") // 10000
        zones = rng.choice(zone.dropna().values, n)
        out[c] = (zones * 10000 + rng.integers(1, 9999, n)).astype(float)
    out["feature_61"] = [f"{int(z):06d}" for z in out["feature_29"]]
    return out


def generate(seed=cfg.RANDOM_STATE):
    rng = np.random.default_rng(seed)
    demo, acc, enq = dp.load_tables("real")
    n = len(demo)
    month = demo[cfg.APP_DATE].dt.to_period("M")

    # labels and application dates: same months, same monthly bad rate
    syn = pd.DataFrame({cfg.ID_COL: np.arange(1, n + 1)})
    pick = rng.integers(0, n, n)
    syn["app"] = pd.Series(demo[cfg.APP_DATE].values[pick] + pd.to_timedelta(rng.integers(-3, 4, n), unit="D")).clip(
        demo[cfg.APP_DATE].min(), demo[cfg.APP_DATE].max())
    rate = demo.groupby(month)[cfg.TARGET].mean()
    syn[cfg.TARGET] = (rng.random(n) < pd.Series(syn["app"]).dt.to_period("M").map(rate).fillna(demo[cfg.TARGET].mean()).values).astype(int)

    by_label = {k: demo.loc[demo[cfg.TARGET] == k, cfg.ID_COL].values for k in (0, 1)}
    real_app = demo.set_index(cfg.ID_COL)[cfg.APP_DATE]
    syn["acc_template"] = [rng.choice(by_label[k]) for k in syn[cfg.TARGET]]
    syn["enq_template"] = [rng.choice(by_label[k]) for k in syn[cfg.TARGET]]

    # ---- accounts: one real customer's history, re-anchored and jittered
    a = acc.merge(syn[[cfg.ID_COL, "app", "acc_template"]].rename(columns={cfg.ID_COL: "new_id"}),
                  left_on=cfg.ID_COL, right_on="acc_template")
    shift = a["app"] - a[cfg.ID_COL].map(real_app)
    for c in dp.ACC_DATES:
        a[c] = a[c] + shift
    for c in ["high_credit_amt", "cur_balance_amt", "amt_past_due", "creditlimit", "cashlimit", "actualpaymentamount"]:
        a[c] = np.round(a[c] * rng.lognormal(0, 0.15, len(a)))
    a["dt_opened"] = a["app"]
    a[cfg.ID_COL] = a["new_id"]
    acc_out = a[acc.columns].copy()
    for c in dp.ACC_DATES:
        acc_out[c] = _fmt(acc_out[c])

    # ---- enquiries: a different real customer's enquiries, re-anchored and jittered
    e = enq.merge(syn[[cfg.ID_COL, "app", "enq_template"]].rename(columns={cfg.ID_COL: "new_id"}),
                  left_on=cfg.ID_COL, right_on="enq_template")
    shift = e["app"] - e[cfg.ID_COL].map(real_app)
    e["enquiry_dt"] = e["enquiry_dt"] + shift
    e["upload_dt"] = e["upload_dt"] + shift
    e["dt_opened"] = e["app"]
    e["enq_amt"] = np.round(e["enq_amt"] * rng.lognormal(0, 0.15, len(e)), -2)
    e[cfg.ID_COL] = e["new_id"]
    enq_out = e[enq.columns].copy()
    for c in ("dt_opened", "upload_dt", "enquiry_dt"):
        enq_out[c] = _fmt(enq_out[c])

    # ---- demographics: column-wise sampling within label (rows never copied)
    d = pd.DataFrame({"dt_opened": _fmt(syn["app"]), cfg.ID_COL: syn[cfg.ID_COL],
                      "entry_time": _fmt(syn["app"] - pd.to_timedelta(rng.integers(0, 8, n), unit="D"))})
    fake = _fake_identifiers(n, rng, demo)
    for c in [c for c in demo.columns if c.startswith("feature_")]:
        if c in fake:
            d[c] = fake[c]
            continue
        vals = np.empty(n, dtype=object)
        for k in (0, 1):
            m = (syn[cfg.TARGET] == k).values
            pool = demo.loc[demo[cfg.TARGET] == k, c].values
            vals[m] = rng.choice(pool, m.sum())
        s = pd.Series(vals)
        if pd.api.types.is_numeric_dtype(demo[c]):
            s = pd.to_numeric(s, errors="coerce")
            if demo[c].nunique() > 50:                                  # continuous: jitter
                s = (s * rng.lognormal(0, 0.05, n)).round(0)
        d[c] = s
    d[cfg.TARGET] = syn[cfg.TARGET].values
    d = d[demo.drop(columns=[cfg.APP_DATE]).columns]

    cfg.SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    d.to_csv(cfg.SYNTHETIC_DIR / "Cust_Demographics.csv.gz", index=False)
    acc_out.to_csv(cfg.SYNTHETIC_DIR / "Cust_Account.csv.gz", index=False)
    enq_out.to_csv(cfg.SYNTHETIC_DIR / "Cust_Enquiry.csv.gz", index=False)
    return d, acc_out, enq_out


if __name__ == "__main__":
    d, a, e = generate()
    print("synthetic:", d.shape, a.shape, e.shape, "bad rate", round(d[cfg.TARGET].mean(), 4))
