"""Per-customer reasons: native SHAP contributions for tree boosters, coefficient x value for linear
models, translated into plain language for credit officers."""
import numpy as np
import pandas as pd

LABELS = {
    "acc_n": "number of bureau accounts", "acc_open_n": "number of open accounts", "acc_open_share": "share of accounts still open",
    "acc_individual_share": "share of accounts held individually", "acc_opened_6m": "accounts opened in the last 6 months",
    "acc_opened_12m": "accounts opened in the last 12 months", "acc_oldest_m": "age of oldest account (months)",
    "acc_newest_m": "age of newest account (months)", "acc_mean_age_m": "average account age (months)",
    "months_since_last_payment": "months since last payment", "total_high_credit": "total credit ever extended",
    "total_balance": "total outstanding balance", "total_overdue": "total overdue amount", "card_n": "number of credit cards",
    "card_limit_total": "total card limit", "card_balance_total": "total card balance", "card_utilisation": "card utilisation",
    "balance_to_high_credit": "balance as share of credit extended", "dpd_max_ever": "worst days-past-due ever",
    "dpd_avg": "average days past due", "dpd_months_30plus": "months 30+ days late", "dpd_months_60plus": "months 60+ days late",
    "dpd_months_90plus": "months 90+ days late", "accounts_ever_30plus": "accounts ever 30+ days late",
    "any_severe_status": "any account written off / sub-standard", "months_since_last_30plus": "months since last 30+ days late",
    "late_last3m_accounts": "accounts paid late in the last 3 months", "dpd30_last6m_accounts": "accounts 30+ days late in the last 6 months",
    "dpd30_last12m_accounts": "accounts 30+ days late in the last 12 months", "history_months_reported": "months of repayment history",
    "history_no_data_share": "share of months with no repayment data", "delinquent_month_share": "share of months paid 30+ days late",
    "enq_n": "credit enquiries (all time)", "enq_days_since_last": "days since last credit enquiry",
    "enq_amount_mean": "average amount enquired", "enq_amount_max": "largest amount enquired", "enq_purposes_distinct": "different credit products enquired about",
    "enq_last_30d": "credit enquiries in the last 30 days", "enq_last_90d": "credit enquiries in the last 90 days",
    "enq_last_180d": "credit enquiries in the last 180 days", "enq_last_365d": "credit enquiries in the last 12 months",
    "enq_card_last_365d": "card enquiries in the last 12 months", "enq_personal_loan_last_365d": "personal-loan enquiries in the last 12 months",
    "has_bureau_history": "has a credit bureau history",
    "n_credit_card": "credit card accounts", "n_personal_loan": "personal loans", "n_consumer_loan": "consumer loans",
    "n_auto_loan": "auto loans", "n_housing_loan": "housing loans", "n_two_wheeler_loan": "two-wheeler loans", "n_gold_loan": "gold loans",
}


TARGET_ENCODED = {"feature_15", "feature_16", "feature_28", "feature_43", "feature_48"}


def label(name):
    base = name.replace("missingindicator_", "")
    if base in LABELS:
        return LABELS[base]
    if base in TARGET_ENCODED:
        return f"application field {base.split('_')[1]} (track record of this category)"
    if base.startswith("feature_"):
        parts = base.split("_", 2)
        field = f"application field {parts[1]}"
        if len(parts) == 3 and parts[2] not in ("zone", "year"):
            return f"{field} = {parts[2]}"
        if len(parts) == 3:
            return f"{field} ({parts[2]})"
        return field
    return base.replace("_", " ")


def contributions(model, X):
    """-> DataFrame (rows x model features) of contributions to the log-odds, plus the matrix itself."""
    steps = dict(model.named_steps)
    clf = model.steps[-1][1]
    Xt = model[:-1].transform(X)
    if hasattr(clf, "booster_"):                                  # LightGBM
        c = clf.booster_.predict(Xt, pred_contrib=True)[:, :-1]
    elif hasattr(clf, "get_booster"):                             # XGBoost
        import xgboost as xgb
        c = clf.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)[:, :-1]
    elif hasattr(clf, "coef_"):                                   # linear / WOE scorecard
        Z = np.asarray(Xt, float)
        c = (Z - Z.mean(axis=0)) * clf.coef_[0] if len(Z) > 1 else Z * clf.coef_[0]
    else:
        return None, Xt
    return pd.DataFrame(c, columns=Xt.columns, index=X.index), Xt


def top_reasons(model, X_row, k=5):
    c, Xt = contributions(model, X_row)
    if c is None:
        return []
    row = c.iloc[0]
    out = []
    for f in row.abs().sort_values(ascending=False).index[:k]:
        v = Xt.iloc[0][f]
        out.append({"feature": f, "label": label(f), "value": None if pd.isna(v) else round(float(v), 4),
                    "contribution_log_odds": round(float(row[f]), 4),
                    "effect": "raises risk" if row[f] > 0 else "lowers risk"})
    return out
