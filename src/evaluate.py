"""Credit-risk evaluation: Gini, KS, rank ordering by decile, calibration, score scaling, bands."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

import config as cfg


def gini(y, p):
    return 2 * roc_auc_score(y, p) - 1


def ks_statistic(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def compute_metrics(y, p):
    y = np.asarray(y)
    return {"gini": round(gini(y, p), 4), "roc_auc": round(roc_auc_score(y, p), 4), "ks": round(ks_statistic(y, p), 4),
            "pr_auc": round(average_precision_score(y, p), 4), "brier": round(brier_score_loss(y, p), 5),
            "bad_rate": round(float(y.mean()), 4), "n": int(len(y))}


def decile_table(y, p, n=10):
    """Decile 10 = highest predicted risk (the brief's convention)."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["decile"] = pd.qcut(d["p"].rank(method="first"), n, labels=range(1, n + 1)).astype(int)
    t = d.groupby("decile").agg(customers=("y", "size"), bads=("y", "sum"), bad_rate=("y", "mean"),
                                min_p=("p", "min"), max_p=("p", "max")).sort_index(ascending=False)
    t["cum_bad_capture"] = t["bads"].cumsum() / t["bads"].sum()
    t["lift"] = t["bad_rate"] / d["y"].mean()
    return t.reset_index()


def rank_order_breaks(table):
    """Number of places where a riskier decile has a LOWER bad rate than the next safer one."""
    r = table.sort_values("decile")["bad_rate"].values
    return int(sum(r[i] > r[i + 1] for i in range(len(r) - 1)))


# ---------------------------------------------------------------- scorecard scaling
FACTOR = cfg.SCORE_PDO / np.log(2)
OFFSET = cfg.SCORE_BASE - FACTOR * np.log(cfg.SCORE_BASE_ODDS)


def prob_to_score(p):
    """Higher score = safer. 600 points at 50:1 good:bad odds, +20 points doubles the odds."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.round(OFFSET + FACTOR * np.log((1 - p) / p)).astype(int)


def band_cutoffs(scores, decline_share=cfg.DECLINE_SHARE, refer_share=cfg.REFER_SHARE):
    """Score cut-offs set on development (out-of-fold) scores: lowest 10% decline, next 20% refer."""
    s = np.asarray(scores)
    return {"decline_below": int(np.quantile(s, decline_share)),
            "refer_below": int(np.quantile(s, decline_share + refer_share))}


def decision(score, cut):
    if score < cut["decline_below"]:
        return "decline"
    if score < cut["refer_below"]:
        return "refer"
    return "approve"


def band_table(y, scores, cut):
    d = pd.DataFrame({"y": np.asarray(y), "decision": [decision(s, cut) for s in scores]})
    t = d.groupby("decision").agg(customers=("y", "size"), bads=("y", "sum"), bad_rate=("y", "mean"))
    t["share"] = t["customers"] / len(d)
    t["bad_capture"] = t["bads"] / d["y"].sum()
    return t.reindex(["approve", "refer", "decline"]).reset_index()
