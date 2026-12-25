"""Hyperparameter tuning with Optuna (TPE), cross-validated on the development window only.

Each configuration is scored by mean ROC-AUC (Gini = 2*AUC - 1) over stratified folds, so the
out-of-time test never influences the search. Every trial is a nested MLflow run.
"""
import json

import mlflow
import optuna
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

import config as cfg
from src import data_prep as dp

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEARCH_SPACES = {
    "lightgbm": lambda t: dict(
        n_estimators=t.suggest_int("n_estimators", 200, 1000, step=50),
        learning_rate=t.suggest_float("learning_rate", 0.005, 0.08, log=True),
        num_leaves=t.suggest_int("num_leaves", 4, 48, log=True),
        min_child_samples=t.suggest_int("min_child_samples", 20, 300, log=True),
        subsample=t.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
        colsample_bytree=t.suggest_float("colsample_bytree", 0.2, 0.9),
        reg_lambda=t.suggest_float("reg_lambda", 0.01, 50.0, log=True),
        min_split_gain=t.suggest_float("min_split_gain", 0.0, 0.5)),
    "xgboost": lambda t: dict(
        n_estimators=t.suggest_int("n_estimators", 200, 1000, step=50),
        learning_rate=t.suggest_float("learning_rate", 0.005, 0.08, log=True),
        max_depth=t.suggest_int("max_depth", 2, 6),
        min_child_weight=t.suggest_float("min_child_weight", 1.0, 50.0, log=True),
        subsample=t.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=t.suggest_float("colsample_bytree", 0.2, 0.9),
        reg_lambda=t.suggest_float("reg_lambda", 0.01, 50.0, log=True),
        gamma=t.suggest_float("gamma", 0.0, 2.0)),
}


def build(family, params):
    if family == "lightgbm":
        return LGBMClassifier(objective="binary", random_state=cfg.RANDOM_STATE, n_jobs=2, verbose=-1, **params)
    return XGBClassifier(random_state=cfg.RANDOM_STATE, n_jobs=2, tree_method="hist", eval_metric="auc", **params)


def tune(family, X, y, groups, n_trials=None):
    n_trials = n_trials or cfg.TUNING_TRIALS[family]
    cv = StratifiedKFold(cfg.CV_FOLDS, shuffle=True, random_state=cfg.RANDOM_STATE)
    num, low, mid = groups

    def objective(trial):
        params = SEARCH_SPACES[family](trial)
        pipe = Pipeline([("pre", dp.build_preprocessor(num, low, mid)), ("clf", build(family, params))])
        auc = cross_val_score(pipe, X, y, cv=cv, scoring=cfg.TUNING_METRIC).mean()
        with mlflow.start_run(run_name=f"{family}_trial_{trial.number}", nested=True):
            mlflow.log_params(params)
            mlflow.log_metric("cv_gini", 2 * auc - 1)
        return auc

    with mlflow.start_run(run_name=f"{family}_optuna_search"):
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg.RANDOM_STATE))
        study.optimize(objective, n_trials=n_trials)
        best = dict(study.best_params)
        if family == "lightgbm":
            best["subsample_freq"] = 1
        mlflow.log_params({f"best_{k}": v for k, v in best.items()})
        mlflow.log_metric("best_cv_gini", 2 * study.best_value - 1)
    history = [{"trial": t.number, "cv_gini": 2 * t.value - 1, **t.params} for t in study.trials]
    return best, 2 * study.best_value - 1, history


def run_all():
    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(cfg.EXPERIMENT_NAME)
    t = dp.build_customer_table()
    dev = dp.get_splits(t)["development"]
    groups = dp.feature_columns(t)
    X, y = dp.xy(dev, sum(groups, []))
    out, hist = {}, {}
    for family in ("lightgbm", "xgboost"):
        best, score, h = tune(family, X, y, groups)
        out[family] = {"params": best, "cv_gini": round(score, 4)}
        hist[family] = h
        print(family, round(score, 4), best, flush=True)
    (cfg.ARTIFACT_DIR / "best_params.json").write_text(json.dumps(out, indent=2))
    (cfg.ARTIFACT_DIR / "tuning_history.json").write_text(json.dumps(hist, indent=2))
    return out


if __name__ == "__main__":
    run_all()
