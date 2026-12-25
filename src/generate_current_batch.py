"""Two monitoring batches built from the out-of-time window (applications the model never trained on).

current_batch_stable.csv  OOT applications as they are
current_batch.csv         the same applications under a simulated credit stress: more recent
                          enquiries (credit hunger), higher card utilisation and balances, more
                          recent missed payments, and a shift towards entry-level cards
"""
import json

import numpy as np
import pandas as pd

import config as cfg
from src import data_prep as dp


def make_batches(n=3000, seed=cfg.RANDOM_STATE):
    rng = np.random.default_rng(seed)
    t = dp.build_customer_table()
    oot = dp.get_splits(t)["oot"]
    schema = json.loads((cfg.ARTIFACT_DIR / "input_schema.json").read_text())
    cols = schema["numeric"] + schema["categorical"] + schema["target_encoded"]
    stable = oot.sample(min(n, len(oot)), random_state=seed)[cols].reset_index(drop=True)
    stress = stable.copy()
    for c in ("enq_last_30d", "enq_last_90d", "enq_last_180d", "enq_last_365d", "enq_n", "enq_personal_loan_last_365d"):
        stress[c] = np.round(stress[c] * rng.uniform(1.6, 2.4, len(stress)) + rng.poisson(1.0, len(stress)))
    stress["enq_days_since_last"] = stress["enq_days_since_last"] * rng.uniform(0.2, 0.6, len(stress))
    stress["card_utilisation"] = (stress["card_utilisation"].fillna(0.3) + rng.uniform(0.15, 0.45, len(stress))).clip(0, 5)
    stress["card_balance_total"] = stress["card_balance_total"] * rng.uniform(1.3, 1.8, len(stress))
    stress["balance_to_high_credit"] = (stress["balance_to_high_credit"] * rng.uniform(1.2, 1.6, len(stress))).clip(upper=5)
    hit = rng.random(len(stress)) < 0.30
    stress.loc[hit, "late_last3m_accounts"] += 1
    stress.loc[hit, "dpd30_last6m_accounts"] += 1
    stress.loc[hit, "dpd30_last12m_accounts"] += 1
    stress.loc[hit, "months_since_last_30plus"] = rng.integers(0, 4, hit.sum())
    if "feature_1" in stress:
        entry = stress["feature_1"].value_counts().index[-1]
        flip = rng.random(len(stress)) < 0.25
        stress.loc[flip, "feature_1"] = entry
    stable.to_csv(cfg.ARTIFACT_DIR / "current_batch_stable.csv", index=False)
    stress.to_csv(cfg.ARTIFACT_DIR / "current_batch.csv", index=False)
    return stable, stress


if __name__ == "__main__":
    s, c = make_batches()
    print("stable", s.shape, "stressed", c.shape)
