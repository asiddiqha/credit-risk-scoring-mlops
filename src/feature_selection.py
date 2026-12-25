"""Feature selection, done five ways and then tested by ablation, on the development window only.

  Credit classics  Information Value (WOE binning) and univariate Gini on the raw customer columns
  Filter           near-zero variance, highly correlated pairs (|Spearman| > 0.9), mutual information
  Wrapper          RFECV (recursive feature elimination, cross-validated ROC-AUC)
  Embedded         L1-regularised logistic regression (Lasso), LightGBM gain importance
  Model-agnostic   permutation importance on an internal 20% hold-out of the development window
  Projection       PCA: how many components carry the variance, and does a model on them compete?

Each method ranks the features; the consensus rank is the mean rank. The ablation then trains the
same model on the top-k consensus features for several k and compares 5-fold CV Gini, so the final
feature set is chosen by evidence rather than by any single method.
"""
import json

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFECV, VarianceThreshold, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config as cfg
from src import data_prep as dp
from src import woe
from src.features import ColumnSubset

OUT_DIR = cfg.ARTIFACT_DIR / "feature_selection"


def lgbm(**kw):
    p = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.6, reg_lambda=3.0, random_state=cfg.RANDOM_STATE, n_jobs=2, verbose=-1)
    p.update(kw)
    return LGBMClassifier(**p)


def development_matrix():
    t = dp.build_customer_table()
    dev = dp.get_splits(t)["development"]
    num, low, mid = dp.feature_columns(t)
    cols = num + low + mid
    X, y = dp.xy(dev, cols)
    pre = dp.build_preprocessor(num, low, mid)
    Xt = pre.fit_transform(X, y)
    return dev, X, y, Xt, (num, low, mid)


def credit_classics(X, y):
    iv = woe.information_value(X, X.columns, y)
    g = {}
    for c in X.select_dtypes("number").columns:
        x = X[c].fillna(X[c].median())
        g[c] = abs(2 * roc_auc_score(y, x) - 1) if x.nunique() > 1 else 0.0
    iv["univariate_gini"] = pd.Series(g)
    return iv


def filter_methods(Xt, y):
    vt = VarianceThreshold(threshold=1e-6).fit(Xt.fillna(0))
    low_var = list(Xt.columns[~vt.get_support()])
    corr = Xt.corr(method="spearman").abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    pairs = (upper.stack().loc[lambda s: s > 0.90].sort_values(ascending=False)
             .reset_index().rename(columns={"level_0": "feature_a", "level_1": "feature_b", 0: "spearman"}))
    mi = mutual_info_classif(Xt.fillna(Xt.median()), y, random_state=cfg.RANDOM_STATE)
    return pd.DataFrame({"mutual_info": mi}, index=Xt.columns), low_var, pairs


def wrapper_rfecv(Xt, y):
    cv = StratifiedKFold(cfg.CV_FOLDS, shuffle=True, random_state=cfg.RANDOM_STATE)
    rfe = RFECV(lgbm(n_estimators=200), step=5, cv=cv, scoring="roc_auc", min_features_to_select=5, n_jobs=1).fit(Xt, y)
    res = rfe.cv_results_
    n_feats = [max(5, Xt.shape[1] - 5 * i) for i in range(len(res["mean_test_score"]))][::-1]
    curve = pd.DataFrame({"n_features": n_feats, "cv_gini": 2 * res["mean_test_score"] - 1})
    return pd.Series(rfe.ranking_, index=Xt.columns, name="rfecv_rank"), int(rfe.n_features_), curve


def embedded_lasso(Xt, y):
    Xs = StandardScaler().fit_transform(Xt.fillna(Xt.median()))
    path = []
    for C in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.3):
        m = LogisticRegression(penalty="l1", C=C, solver="liblinear", class_weight="balanced", max_iter=2000).fit(Xs, y)
        path.append({"C": C, "non_zero": int((m.coef_ != 0).sum())})
    chosen = 0.02
    m = LogisticRegression(penalty="l1", C=chosen, solver="liblinear", class_weight="balanced", max_iter=2000).fit(Xs, y)
    return pd.Series(m.coef_[0], index=Xt.columns, name="lasso_coef"), pd.DataFrame(path), chosen


def embedded_tree(Xt, y):
    m = lgbm().fit(Xt, y)
    gain = pd.Series(m.booster_.feature_importance("gain"), index=Xt.columns, name="lgbm_gain")
    return gain / gain.sum()


def permutation(Xt, y):
    Xa, Xb, ya, yb = train_test_split(Xt, y, test_size=0.2, stratify=y, random_state=cfg.RANDOM_STATE)
    m = lgbm().fit(Xa, ya)
    r = permutation_importance(m, Xb, yb, scoring="roc_auc", n_repeats=5, random_state=cfg.RANDOM_STATE, n_jobs=1)
    return pd.DataFrame({"perm_importance": r.importances_mean, "perm_std": r.importances_std}, index=Xt.columns)


def pca_analysis(Xt, y):
    Xf = Xt.fillna(Xt.median())
    pca = PCA(random_state=cfg.RANDOM_STATE).fit(StandardScaler().fit_transform(Xf))
    cum = np.cumsum(pca.explained_variance_ratio_)
    n90, n95 = int(np.searchsorted(cum, 0.90) + 1), int(np.searchsorted(cum, 0.95) + 1)
    cv = StratifiedKFold(5, shuffle=True, random_state=cfg.RANDOM_STATE)
    pca_pipe = Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=n95, random_state=cfg.RANDOM_STATE)), ("clf", lgbm())])
    s_pca = cross_val_score(pca_pipe, Xf, y, cv=cv, scoring="roc_auc").mean()
    s_raw = cross_val_score(lgbm(), Xt, y, cv=cv, scoring="roc_auc").mean()
    return {"cumulative": cum.round(5).tolist(), "n_components_90": n90, "n_components_95": n95, "n_features": Xt.shape[1],
            "cv_gini_pca95": round(2 * s_pca - 1, 4), "cv_gini_original": round(2 * s_raw - 1, 4)}


def consensus(table):
    r = pd.DataFrame(index=table.index)
    r["mutual_info"] = table["mutual_info"].rank(ascending=False)
    r["rfecv"] = table["rfecv_rank"].rank(ascending=True)
    r["lasso"] = table["lasso_coef"].abs().rank(ascending=False)
    r["lgbm_gain"] = table["lgbm_gain"].rank(ascending=False)
    r["permutation"] = table["perm_importance"].rank(ascending=False)
    r["mean_rank"] = r.mean(axis=1)
    r["votes_top25"] = (r.drop(columns="mean_rank") <= 25).sum(axis=1)
    return r.sort_values("mean_rank")


def ablation(X, y, groups, ordered, ks=(15, 25, 40, 60, None)):
    num, low, mid = groups
    cv = StratifiedKFold(cfg.CV_FOLDS_EVAL, shuffle=True, random_state=cfg.RANDOM_STATE)
    demo_num = [c for c in num if c.startswith("feature_")]
    bureau = [c for c in num if not c.startswith("feature_")]
    sets = {"application data only": (demo_num, low, mid, None), "bureau data only": (bureau, [], [], None)}
    for k in ks:
        sets["all features" if k is None else f"top {k} consensus"] = (num, low, mid, None if k is None else ordered[:k])
    rows = []
    for name, (n, l, m, keep) in sets.items():
        pipe = Pipeline([("pre", dp.build_preprocessor(n, l, m)), ("select", ColumnSubset(keep)), ("clf", lgbm())])
        s = cross_val_score(pipe, X[n + l + m], y, cv=cv, scoring="roc_auc")
        rows.append({"feature_set": name, "k": len(keep) if keep else None,
                     "cv_gini": 2 * s.mean() - 1, "cv_gini_std": 2 * s.std()})
    return pd.DataFrame(rows).round(4)


def run():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev, X, y, Xt, groups = development_matrix()
    iv = credit_classics(X, y)
    table, low_var, pairs = filter_methods(Xt, y)
    rfe_rank, rfe_n, rfe_curve = wrapper_rfecv(Xt, y)
    lasso, lasso_path, C = embedded_lasso(Xt, y)
    table = table.join(rfe_rank).join(lasso).join(embedded_tree(Xt, y)).join(permutation(Xt, y))
    ranks = consensus(table)
    pca = pca_analysis(Xt, y)
    abl = ablation(X, y, groups, list(ranks.index))
    best = abl[abl["feature_set"].str.startswith(("top", "all"))].sort_values("cv_gini", ascending=False).iloc[0]
    selected = list(ranks.index[: int(best["k"])]) if pd.notna(best["k"]) else list(ranks.index)

    iv.to_csv(OUT_DIR / "information_value.csv")
    table.to_csv(OUT_DIR / "method_scores.csv")
    ranks.to_csv(OUT_DIR / "consensus_ranks.csv")
    rfe_curve.to_csv(OUT_DIR / "rfecv_curve.csv", index=False)
    lasso_path.to_csv(OUT_DIR / "lasso_path.csv", index=False)
    pairs.to_csv(OUT_DIR / "high_correlation_pairs.csv", index=False)
    abl.to_csv(OUT_DIR / "ablation.csv", index=False)
    summary = {"n_raw_columns": int(X.shape[1]), "n_model_features": int(Xt.shape[1]), "low_variance_features": low_var,
               "high_correlation_pairs": len(pairs), "iv_strong_or_medium": int((iv["iv"] >= 0.1).sum()),
               "iv_useless": int((iv["iv"] < 0.02).sum()), "rfecv_optimal_n": rfe_n, "lasso_C": C,
               "lasso_non_zero": int((lasso != 0).sum()), "pca": pca, "ablation_best": best.to_dict(),
               "selected_features": selected, "selected_count": len(selected)}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    s = run()
    print(json.dumps({k: v for k, v in s.items() if k not in ("selected_features", "pca", "low_variance_features")}, indent=2, default=str))
    print("PCA:", {k: v for k, v in s["pca"].items() if k != "cumulative"})
