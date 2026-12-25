"""Train candidates, track in MLflow, choose by cross-validated Gini, test once out-of-time, register.

Candidates (each a full sklearn Pipeline: raw customer columns -> features -> model):
  logistic_regression        median impute, signed log, scaling, class-balanced logistic regression
  woe_logistic_scorecard     WOE binning (IV >= 0.02) + logistic regression: the traditional bank scorecard
  decision_tree              depth-5 tree (interpretable rules)
  random_forest              500 balanced trees
  hist_gradient_boosting     scikit-learn histogram boosting
  lightgbm_default           LightGBM with sensible defaults
  lightgbm_tuned             Optuna-tuned LightGBM
  xgboost_tuned              Optuna-tuned XGBoost
  lightgbm_tuned_selected    tuned LightGBM on the consensus-selected feature subset

Selection: mean Gini over 5 stratified folds of the development window (Apr-Oct 2015).
Out-of-time test (Nov-Dec 2015): used once for the selected model, with a bootstrap CI,
rank ordering by decile, KS, calibration and score stability. Score bands (approve / refer /
decline) are set on the development window's out-of-fold scores, never on the test.
"""
import json

import joblib
import matplotlib
import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

import config as cfg
from src import data_prep as dp
from src import evaluate as ev
from src import stats_analysis as sa
from src.features import ColumnSubset
from src.monitoring import population_stability_index
from src.tune import build
from src.woe import WOEEncoder

matplotlib.use("Agg")


def candidates(groups, params, selected):
    num, low, mid = groups
    pre = lambda linear=False: dp.build_preprocessor(num, low, mid, linear=linear)
    lgb_default = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                       colsample_bytree=0.8, random_state=cfg.RANDOM_STATE, n_jobs=2, verbose=-1)
    return {
        "logistic_regression": Pipeline([("pre", pre(True)), ("clf", LogisticRegression(C=0.05, class_weight="balanced", max_iter=5000))]),
        "woe_logistic_scorecard": Pipeline([("woe", WOEEncoder(n_bins=10, min_iv=0.02)), ("clf", LogisticRegression(C=0.1, max_iter=5000))]),
        "decision_tree": Pipeline([("pre", pre()), ("clf", DecisionTreeClassifier(max_depth=5, min_samples_leaf=100, class_weight="balanced", random_state=cfg.RANDOM_STATE))]),
        "random_forest": Pipeline([("pre", pre()), ("clf", RandomForestClassifier(n_estimators=500, min_samples_leaf=20, max_features=0.3, class_weight="balanced_subsample", n_jobs=2, random_state=cfg.RANDOM_STATE))]),
        "hist_gradient_boosting": Pipeline([("pre", pre()), ("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=1.0, max_iter=300, random_state=cfg.RANDOM_STATE))]),
        "lightgbm_default": Pipeline([("pre", pre()), ("clf", LGBMClassifier(**lgb_default))]),
        "lightgbm_tuned": Pipeline([("pre", pre()), ("clf", build("lightgbm", params["lightgbm"]["params"]))]),
        "xgboost_tuned": Pipeline([("pre", pre()), ("clf", build("xgboost", params["xgboost"]["params"]))]),
        "lightgbm_tuned_selected": Pipeline([("pre", pre()), ("select", ColumnSubset(selected)), ("clf", build("lightgbm", params["lightgbm"]["params"]))]),
    }


def _fold_ginis(y, p, folds):
    return [ev.gini(y[idx], p[idx]) for _, idx in folds]


def run(register=True, extra_data=None, run_tag="training"):
    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(cfg.EXPERIMENT_NAME)
    t = dp.build_customer_table()
    splits = dp.get_splits(t)
    dev, oot = splits["development"], splits["oot"]
    if extra_data is not None:                              # retraining on a newer labelled window
        dev = pd.concat([dev, extra_data])
    groups = dp.feature_columns(t)
    cols = sum(groups, [])
    X, y = dp.xy(dev, cols)
    Xo, yo = dp.xy(oot, cols)
    params = json.loads((cfg.ARTIFACT_DIR / "best_params.json").read_text())
    fs = json.loads((cfg.ARTIFACT_DIR / "feature_selection" / "summary.json").read_text())
    cands = candidates(groups, params, fs["selected_features"])

    cv = StratifiedKFold(cfg.CV_FOLDS_EVAL, shuffle=True, random_state=cfg.RANDOM_STATE)
    folds = list(cv.split(X, y))
    yv = y.values
    rows, oof = [], {}
    for name, pipe in cands.items():
        with mlflow.start_run(run_name=name) as r:
            p = cross_val_predict(pipe, X, y, cv=folds, method="predict_proba")[:, 1]
            oof[name] = p
            m = ev.compute_metrics(yv, p)
            fg = _fold_ginis(yv, p, folds)
            m.update({"cv_gini_mean_of_folds": round(float(np.mean(fg)), 4), "cv_gini_fold_std": round(float(np.std(fg)), 4)})
            mlflow.log_params({"model": name, "data_source": cfg.DATA_SOURCE, "dev_rows": len(X), "n_raw_columns": len(cols),
                               **{f"clf__{k}": v for k, v in pipe.named_steps["clf"].get_params().items()
                                  if isinstance(v, (int, float, str, bool)) and v is not None}})
            mlflow.log_metrics({f"cv_{k}": v for k, v in m.items() if isinstance(v, float)})
            mlflow.set_tag("stage", run_tag)
            rows.append({"model": name, "run_id": r.info.run_id, **{f"cv_{k}": v for k, v in m.items()}})
            print(f"{name:26s} CV Gini {m['gini']:.4f} (fold std {m['cv_gini_fold_std']:.3f})", flush=True)

    comparison = pd.DataFrame(rows).sort_values("cv_gini", ascending=False).reset_index(drop=True)
    best_name = comparison.iloc[0]["model"]
    best_run = comparison.iloc[0]["run_id"]
    model = clone(cands[best_name]).fit(X, y)

    # ---- score bands from development out-of-fold scores
    dev_scores = ev.prob_to_score(oof[best_name])
    cut = ev.band_cutoffs(dev_scores)

    # ---- out-of-time test, once
    po = model.predict_proba(Xo)[:, 1]
    so = ev.prob_to_score(po)
    oot_m = ev.compute_metrics(yo.values, po)
    ci = sa.bootstrap_ci(ev.gini, yo.values, po, n_boot=1000)
    deciles = ev.decile_table(yo.values, po)
    bands = ev.band_table(yo.values, so, cut)
    score_psi = population_stability_index(pd.Series(dev_scores), pd.Series(so))
    calib = deciles[["decile", "bad_rate"]].assign(mean_predicted=pd.DataFrame({"p": po, "d": pd.qcut(pd.Series(po).rank(method="first"), 10, labels=range(1, 11)).astype(int)}).groupby("d")["p"].mean().sort_index(ascending=False).values)
    # explainable alternative, reported for information (not used for selection)
    sc = clone(cands["woe_logistic_scorecard"]).fit(X, y)
    sc_oot = ev.compute_metrics(yo.values, sc.predict_proba(Xo)[:, 1])

    with mlflow.start_run(run_id=best_run):
        mlflow.log_metrics({f"oot_{k}": v for k, v in oot_m.items() if isinstance(v, float)})
        mlflow.log_metrics({"oot_gini_ci_low": ci[1], "oot_gini_ci_high": ci[2], "score_psi_dev_vs_oot": score_psi,
                            "rank_order_breaks": ev.rank_order_breaks(deciles)})
        model_info = mlflow.sklearn.log_model(model, name="model", input_example=X.head(3))
        mlflow.set_tag("selected", "true")

    version, promoted, previous = None, True, None
    if register:
        mv = mlflow.register_model(model_info.model_uri, cfg.REGISTERED_MODEL)
        version = mv.version
        client = MlflowClient()
        try:
            cur = client.get_model_version_by_alias(cfg.REGISTERED_MODEL, "production")
            previous = cur.version
            promoted = float(comparison.iloc[0]["cv_gini"]) >= float(cur.tags.get("cv_gini", "-1")) - 0.005
        except Exception:
            pass
        if promoted:
            client.set_registered_model_alias(cfg.REGISTERED_MODEL, "production", version)
        client.update_model_version(cfg.REGISTERED_MODEL, version,
                                    description=f"{best_name}: CV Gini {comparison.iloc[0]['cv_gini']:.4f}, OOT Gini {oot_m['gini']:.4f} ({run_tag}).")
        for k, v in {"model_type": best_name, "cv_gini": comparison.iloc[0]["cv_gini"], "oot_gini": oot_m["gini"],
                     "oot_ks": oot_m["ks"], "data_source": cfg.DATA_SOURCE, "promoted_to_production": promoted,
                     "previous_production_version": previous, "stage": run_tag}.items():
            client.set_model_version_tag(cfg.REGISTERED_MODEL, version, k, str(v))

    if promoted:
        joblib.dump(model, cfg.ARTIFACT_DIR / "best_model.pkl", compress=3)
    comparison.drop(columns="run_id").to_csv(cfg.ARTIFACT_DIR / "model_comparison.csv", index=False)
    deciles.to_csv(cfg.ARTIFACT_DIR / "oot_deciles.csv", index=False)
    bands.to_csv(cfg.ARTIFACT_DIR / "oot_bands.csv", index=False)
    calib.to_csv(cfg.ARTIFACT_DIR / "oot_calibration.csv", index=False)
    pd.DataFrame({"y": yo.values, "p": po, "score": so}).to_csv(cfg.ARTIFACT_DIR / "oot_predictions.csv", index=False)
    pd.DataFrame({"y": yv, **{k: v for k, v in oof.items()}}).to_csv(cfg.ARTIFACT_DIR / "dev_oof_predictions.csv", index=False)
    X.sample(min(3000, len(X)), random_state=cfg.RANDOM_STATE).to_csv(cfg.ARTIFACT_DIR / "reference_sample.csv", index=False)
    (cfg.ARTIFACT_DIR / "input_schema.json").write_text(json.dumps({"numeric": groups[0], "categorical": groups[1], "target_encoded": groups[2]}, indent=2))
    metrics = {
        "data_source": cfg.DATA_SOURCE, "selected_model": best_name, "selection_metric": "5-fold CV Gini on the development window",
        "development": {"rows": len(X), "bad_rate": round(float(y.mean()), 4), "window": "2015-04 to 2015-10"},
        "cv": {k.replace("cv_", "", 1): v for k, v in comparison.iloc[0].drop(["model", "run_id"]).to_dict().items()},
        "oot": oot_m, "oot_gini_95ci": [round(ci[1], 4), round(ci[2], 4)], "benchmark_gini": cfg.BENCHMARK_GINI,
        "oot_ks": oot_m["ks"], "rank_order_breaks": ev.rank_order_breaks(deciles),
        "top_decile_bad_rate": round(float(deciles.iloc[0]["bad_rate"]), 4), "bottom_decile_bad_rate": round(float(deciles.iloc[-1]["bad_rate"]), 4),
        "top3_decile_bad_capture": round(float(deciles.iloc[2]["cum_bad_capture"]), 4),
        "score_psi_dev_vs_oot": round(score_psi, 4), "band_cutoffs": cut,
        "bands_oot": bands.to_dict(orient="records"),
        "woe_scorecard_oot": sc_oot,
        "registered_version": version, "promoted_to_production": promoted, "previous_production_version": previous,
        "production_alias_version": version if promoted else previous,
        "score_scaling": {"base": cfg.SCORE_BASE, "base_odds": cfg.SCORE_BASE_ODDS, "pdo": cfg.SCORE_PDO},
    }
    (cfg.ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(json.dumps({k: metrics[k] for k in ("selected_model", "cv", "oot", "oot_gini_95ci", "rank_order_breaks", "score_psi_dev_vs_oot", "band_cutoffs")}, indent=2, default=str))
    return metrics


if __name__ == "__main__":
    run()
