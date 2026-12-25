"""Drift monitoring: score PSI, approval-mix shift, per-feature PSI / KS / chi-square, Evidently report.

Reference = a sample of development-window customers. Current = a new batch of applications.
Score PSI is the credit-risk industry's "system stability index"; feature PSI is the
"characteristic stability index".
"""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import stats

import config as cfg

warnings.filterwarnings("ignore")


def population_stability_index(reference, current, bins=10):
    ref = np.asarray(reference, dtype=float); cur = np.asarray(current, dtype=float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if not len(ref) or not len(cur):
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        lo, hi = float(ref.min()), float(ref.max())
        edges = np.linspace(lo - 0.5, hi + 0.5, 3) if lo == hi else np.linspace(lo, hi, 3)
    edges[0], edges[-1] = -np.inf, np.inf
    rh, _ = np.histogram(ref, bins=edges); ch, _ = np.histogram(cur, bins=edges)
    rp, cp = np.maximum(rh / len(ref), 1e-6), np.maximum(ch / len(cur), 1e-6)
    return float(np.sum((cp - rp) * np.log(cp / rp)))


def categorical_drift(ref, cur, col, top=25):
    r0, c0 = ref[col].astype(str), cur[col].astype(str)
    levels = r0.value_counts().index[:top]
    r = r0.where(r0.isin(levels), "other").value_counts()
    c = c0.where(c0.isin(levels), "other").value_counts()
    table = pd.concat([r, c], axis=1).fillna(0)
    _, p, _, _ = stats.chi2_contingency(table.values + 0.5)
    rp, cp = np.maximum(table.iloc[:, 0] / table.iloc[:, 0].sum(), 1e-6), np.maximum(table.iloc[:, 1] / table.iloc[:, 1].sum(), 1e-6)
    return {"feature": col, "type": "categorical", "psi": round(float(np.sum((cp - rp) * np.log(cp / rp))), 4), "chi2_p": float(p)}


def _evidently(reference, current):
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
        result = Report([DataDriftPreset()]).run(reference_data=reference, current_data=current)
        result.save_html(str(cfg.ARTIFACT_DIR / "drift_report.html"))
        summary = result.dict() if hasattr(result, "dict") else json.loads(result.json())
        for item in summary.get("metrics", []):
            if "DriftedColumnsCount" in item.get("metric_name", ""):
                v = item.get("value", {})
                return int(v.get("count", 0)), float(v.get("share", 0.0))
    except Exception as exc:   # optional; the PSI tests are the source of truth
        print("Evidently report skipped:", exc)
    return None, None


def run_monitoring(batch_file="current_batch.csv"):
    from src import evaluate as ev
    ref = pd.read_csv(cfg.ARTIFACT_DIR / "reference_sample.csv")
    cur = pd.read_csv(cfg.ARTIFACT_DIR / batch_file)
    schema = json.loads((cfg.ARTIFACT_DIR / "input_schema.json").read_text())
    metrics = json.loads((cfg.ARTIFACT_DIR / "metrics.json").read_text())
    cut = metrics["band_cutoffs"]
    cols = schema["numeric"] + schema["categorical"] + schema["target_encoded"]
    for c in schema["categorical"] + schema["target_encoded"]:
        ref[c], cur[c] = ref[c].astype(object), cur[c].astype(object)
    model = joblib.load(cfg.ARTIFACT_DIR / "best_model.pkl")
    rs, cs = ev.prob_to_score(model.predict_proba(ref[cols])[:, 1]), ev.prob_to_score(model.predict_proba(cur[cols])[:, 1])
    mix = lambda s: pd.Series([ev.decision(x, cut) for x in s]).value_counts(normalize=True).reindex(["approve", "refer", "decline"]).fillna(0).round(4).to_dict()

    rows = []
    for c in schema["numeric"]:
        if ref[c].nunique() > 1:
            a, b = ref[c].dropna(), cur[c].dropna()
            rows.append({"feature": c, "type": "numeric", "psi": round(population_stability_index(a, b), 4),
                         "ks_p": float(stats.ks_2samp(a, b).pvalue) if len(a) and len(b) else 1.0})
    for c in schema["categorical"] + schema["target_encoded"]:
        rows.append(categorical_drift(ref, cur, c))
    feat = pd.DataFrame(rows)
    feat["drifted"] = feat["psi"] > 0.20
    feat.to_csv(cfg.ARTIFACT_DIR / "feature_drift.csv", index=False)
    ev_count, ev_share = _evidently(ref[schema["numeric"]], cur[schema["numeric"]])
    summary = {"batch": batch_file, "score_psi": round(population_stability_index(rs, cs), 4),
               "mean_score_reference": int(np.mean(rs)), "mean_score_current": int(np.mean(cs)),
               "decision_mix_reference": mix(rs), "decision_mix_current": mix(cs),
               "features_checked": int(len(feat)), "features_drifted": int(feat["drifted"].sum()),
               "share_drifted": round(float(feat["drifted"].mean()), 4),
               "top_drifted": feat.sort_values("psi", ascending=False).head(6)[["feature", "psi"]].to_dict("records"),
               "evidently_drifted_columns": ev_count, "evidently_share": ev_share,
               "reference_rows": len(ref), "current_rows": len(cur),
               "interpretation": "PSI < 0.10 stable, 0.10-0.25 monitor, > 0.25 significant shift (score); feature PSI > 0.20 counts as drifted."}
    (cfg.ARTIFACT_DIR / "drift_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    import sys
    print(json.dumps(run_monitoring(*(sys.argv[1:] or [])), indent=2))
