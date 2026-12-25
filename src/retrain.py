"""Multi-signal retraining decision with an auditable record.

Triggers: score PSI > 0.25, or more than 30% of monitored features drifted, or the decline share
moving by more than 50% relative. When triggered, the training pipeline is re-run (tuned
parameters reused), the new version is registered, and the promotion gate decides whether it
replaces production. Every decision, including "no action", is written to
retraining_decision.json.
"""
import json
from datetime import datetime, timezone

import config as cfg

SCORE_PSI_THRESHOLD = 0.25
DRIFT_SHARE_THRESHOLD = 0.30
DECLINE_REL_CHANGE = 0.50


def decide(summary):
    reasons = []
    if summary["score_psi"] > SCORE_PSI_THRESHOLD:
        reasons.append(f"score PSI {summary['score_psi']:.3f} > {SCORE_PSI_THRESHOLD}")
    if summary["share_drifted"] > DRIFT_SHARE_THRESHOLD:
        reasons.append(f"{summary['share_drifted']:.0%} of features drifted > {DRIFT_SHARE_THRESHOLD:.0%}")
    ref, cur = summary["decision_mix_reference"]["decline"], summary["decision_mix_current"]["decline"]
    if ref > 0 and abs(cur - ref) / ref > DECLINE_REL_CHANGE:
        reasons.append(f"decline share moved from {ref:.1%} to {cur:.1%}")
    return reasons


def run_retraining_workflow(execute=True, out_file="retraining_decision.json"):
    summary = json.loads((cfg.ARTIFACT_DIR / "drift_summary.json").read_text())
    reasons = decide(summary)
    decision = {"timestamp": datetime.now(timezone.utc).isoformat(), "batch": summary["batch"],
                "triggered": bool(reasons), "reasons": reasons, "drift_summary": summary}
    if reasons and execute:
        from src.train import run
        m = run(register=True, run_tag="drift_retrain")
        decision.update({"action": "retrained_and_registered", "selected_model": m["selected_model"],
                         "new_version": m["registered_version"], "promoted_to_production": m["promoted_to_production"],
                         "production_version": m["production_alias_version"],
                         "note": "Outcomes for the new batch are not known yet (a customer needs months to reach 30+ DPD), "
                                 "so the retrain refreshes the model on all labelled history and the gate only promotes "
                                 "it if cross-validated Gini holds. In production the retrain would wait for matured labels."})
    elif not reasons:
        decision["action"] = "no_action"
    (cfg.ARTIFACT_DIR / out_file).write_text(json.dumps(decision, indent=2, default=str))
    return decision


if __name__ == "__main__":
    print(json.dumps(run_retraining_workflow(), indent=2, default=str))
