"""Streamlit front end for the credit risk API, written for credit officers and business users.

Plain language first (no model jargon on the main screens), numbers as "x in 100", a decision for
every customer, and the technical detail in "For data scientists" expanders. The app never loads the
model: it calls FastAPI (/score, /model-info). Demo customers are synthetic.
Run (API already on port 8000):   streamlit run streamlit_app.py
"""
import copy
import json
import os
from datetime import datetime, timedelta

import altair as alt
import pandas as pd
import requests
import streamlit as st

import config as cfg

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
SAMPLES = cfg.DATA_DIR / "sample_customers.json"
MODEL_NAMES = {"lightgbm_tuned_selected": "LightGBM (tuned, selected features)", "lightgbm_tuned": "LightGBM (tuned)",
               "xgboost_tuned": "XGBoost (tuned)", "logistic_regression": "Logistic regression",
               "woe_logistic_scorecard": "WOE scorecard (logistic regression)", "random_forest": "Random forest",
               "hist_gradient_boosting": "Histogram gradient boosting", "lightgbm_default": "LightGBM (default settings)",
               "decision_tree": "Decision tree"}
DECISIONS = {"approve": ("Approve", "#2e7d32", "#e8f5e9", "Low risk: approve on standard terms."),
             "refer": ("Refer to underwriter", "#b26a00", "#fff4e0", "Medium risk: an underwriter should review before approving or adjust the limit."),
             "decline": ("Decline", "#c62828", "#fdecea", "High risk: decline, or offer a secured product.")}


def call(method, path, **kw):
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=20, **kw)
        return r.json() if r.ok else {"error": r.text}
    except requests.RequestException as exc:
        return {"error": str(exc)}


def one_in(p):
    return f"about {round(p * 100)} in 100" if p >= 0.02 else f"about 1 in {max(2, round(1 / max(p, 1e-4))):,}"


def artifact(name):
    p = cfg.ARTIFACT_DIR / name
    if not p.exists():
        return None
    return json.loads(p.read_text()) if name.endswith(".json") else pd.read_csv(p)


def what_if(payload, extra_enquiries, missed_payment, balance_change):
    p = copy.deepcopy(payload)
    app_date = datetime.strptime(p["application_date"], cfg.DATE_FORMAT)
    for i in range(extra_enquiries):
        p["enquiries"].append({"enquiry_dt": (app_date - timedelta(days=5 + 3 * i)).strftime(cfg.DATE_FORMAT), "enq_purpose": 5, "enq_amt": 300000})
    cards = [a for a in p["accounts"] if a.get("acct_type") == 10] or p["accounts"]
    if missed_payment and cards:
        a = cards[0]
        a["paymenthistory1"] = '"""060030' + (a.get("paymenthistory1") or "").strip('"') + '"""'
    if balance_change:
        for a in cards:
            if a.get("cur_balance_amt") is not None:
                a["cur_balance_amt"] = round(a["cur_balance_amt"] * (1 + balance_change / 100))
    return p


def gauge(score, cut, lo=520, hi=640):
    pos = lambda s: max(0, min(100, (s - lo) / (hi - lo) * 100))
    d, r = pos(cut["decline_below"]), pos(cut["refer_below"])
    return " ".join(f"""<div style="position:relative;height:18px;border-radius:999px;margin:14px 0 4px;
      background:linear-gradient(90deg,#f6c9c9 0%,#f6c9c9 {d}%,#fde3b3 {d}%,#fde3b3 {r}%,#cfe8d2 {r}%,#cfe8d2 100%)">
      <div style="position:absolute;left:calc({pos(score)}% - 7px);top:-4px;width:14px;height:26px;border-radius:7px;background:#1f2937"></div></div>
      <div style="display:flex;justify-content:space-between;color:#6b7280;font-size:.78rem">
      <span>Decline</span><span>Refer</span><span>Approve</span></div>""".split())


st.set_page_config(page_title="Credit Risk Scoring", page_icon="💳", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 1.6rem; max-width: 1150px;}
.card {border-radius: 16px; padding: 22px 26px; border: 1px solid rgba(0,0,0,.07);}
.big {font-size: 2.4rem; font-weight: 700; line-height: 1.1; margin: 4px 0 2px;}
.muted {color: #6b7280; font-size: .92rem;}
.pill {display:inline-block; padding: 3px 10px; border-radius: 999px; font-size: .8rem; font-weight: 600;}
.reason {padding: 9px 12px; border-radius: 10px; margin-bottom: 7px; font-size: .95rem;}
.kpi {border-radius: 14px; padding: 16px 18px; background: #f5f6fb; height: 100%;}
.kpi strong.n {font-size: 1.8rem; display:block; line-height:1.15;}
</style>""", unsafe_allow_html=True)

health, info = call("GET", "/health"), call("GET", "/model-info")
m = artifact("metrics.json") or {}
left, right = st.columns([3, 1])
with left:
    st.title("💳 Credit Risk Scoring")
    st.markdown('<span class="muted">Ranks credit card customers by their risk of falling <b>30+ days behind on payments</b>, '
                'turns it into a score and a clear decision, and explains why.</span>', unsafe_allow_html=True)
with right:
    ok = health.get("model_loaded")
    bg, fg = ("#e8f5e9", "#2e7d32") if ok else ("#fdecea", "#c62828")
    st.markdown(f'<br><span class="pill" style="background:{bg};color:{fg}">● {"Service online" if ok else "Service offline"}</span>', unsafe_allow_html=True)

if m:
    dec = next((b for b in m.get("bands_oot", []) if b["decision"] == "decline"), {})
    o1, o2, o3 = st.columns(3, gap="medium")
    o1.markdown("""<div class="kpi"><div style="font-weight:700;margin-bottom:6px">⚠️ The problem</div>
        About 4 in 100 card customers fall 30+ days behind. The bank's current model ranks risk with a Gini of 37.9;
        it needs a scoring system it can trust, explain and keep up to date.</div>""", unsafe_allow_html=True)
    o2.markdown("""<div class="kpi"><div style="font-weight:700;margin-bottom:6px">🎯 What this tool does</div>
        Combines the application form with the customer's credit-bureau history (accounts, repayments, recent
        enquiries), gives a score from about 500 (risky) to 650 (safe), a decision, and the reasons behind it.
        Personal identifiers are removed before anything reaches the model.</div>""", unsafe_allow_html=True)
    o3.markdown(f"""<div class="kpi"><div style="font-weight:700;margin-bottom:6px">✅ Result on later customers</div>
        Tested on {m['oot']['n']:,} customers from later months: the riskiest 10% fall behind
        <strong>{m['top_decile_bad_rate'] / max(m['bottom_decile_bad_rate'], 1e-4):.0f}x</strong> as often as the safest 10%, and declining the
        riskiest 10% would avoid <strong>{dec.get('bad_capture', 0):.0%}</strong> of late payers.</div>""", unsafe_allow_html=True)
    st.write("")

tab_check, tab_perf = st.tabs(["🔎 Check a customer", "📊 How well it works"])

with tab_check:
    if not SAMPLES.exists():
        st.warning("Demo customers missing: run python -m src.sample_customers")
    else:
        samples = json.loads(SAMPLES.read_text())
        c1, c2, c3, c4 = st.columns([1.3, 1, 1, 1])
        label = c1.selectbox("Customer (synthetic demo data)", [s["label"] for s in samples])
        payload = next(s["payload"] for s in samples if s["label"] == label)
        extra = c2.number_input("Extra credit enquiries this month", 0, 10, 0)
        bal = c3.slider("Change in card balances (%)", -50, 100, 0, step=10)
        missed = c4.checkbox("Add a recent missed card payment")
        p = what_if(payload, int(extra), missed, bal)
        st.caption(f"Applied on {p['application_date']} · {len(p['accounts'])} bureau accounts · {len(p['enquiries'])} past credit enquiries")
        if st.button("Check credit risk", type="primary", width="stretch"):
            res = call("POST", "/score", json=p)
            if "error" in res:
                st.error("The service could not score this customer: " + res["error"])
            else:
                title, fg, bg, action = DECISIONS[res["decision"]]
                a, b = st.columns([1, 1.25], gap="large")
                with a:
                    st.markdown(f"""<div class="card" style="background:{bg}"><div class="muted">Credit decision</div>
                        <div class="big" style="color:{fg}">{title}</div>
                        <div style="font-size:1.02rem;margin-top:6px">Score <b>{res['score']}</b>. Customers like this fall 30+ days behind
                        <b>{one_in(res['probability_of_default'])}</b> times <span class="muted">(portfolio average: about 4 in 100)</span>.</div>
                        {gauge(res['score'], res['band_cutoffs'])}
                        <div style="margin-top:14px"><b>Suggested action:</b> {action}</div></div>""", unsafe_allow_html=True)
                    k = res.get("key_facts", {})
                    facts = []
                    if k.get("card_utilisation") is not None:
                        facts.append(f"Uses {k['card_utilisation']:.0%} of card limits")
                    n_enq, n_late = int(k.get("enq_last_90d") or 0), int(k.get("dpd30_last12m_accounts") or 0)
                    facts.append(f"{n_enq} credit {'enquiry' if n_enq == 1 else 'enquiries'} in the last 3 months")
                    facts.append(f"{n_late} {'account' if n_late == 1 else 'accounts'} 30+ days late in the last year")
                    st.caption(" · ".join(facts))
                with b:
                    st.markdown("##### Why")
                    for r in res.get("reasons", []):
                        up = r["effect"] == "raises risk"
                        icon, tint, colr = ("▲", "#fdecea", "#c62828") if up else ("▼", "#e8f5e9", "#2e7d32")
                        st.markdown(f'<div class="reason" style="background:{tint}"><b style="color:{colr}">{icon}</b> '
                                    f'{r["label"].capitalize()} <span class="muted">· {r["effect"]}</span></div>', unsafe_allow_html=True)
                    st.caption("The five factors that moved this customer's score the most. Application fields are named by number because the bank withheld their meaning.")
                    if res.get("identifier_fields_removed"):
                        st.caption("🔒 Removed or generalised before scoring: " + ", ".join(res["identifier_fields_removed"]))
                with st.expander("For data scientists: raw API response"):
                    st.json(res)

with tab_perf:
    if not m:
        st.warning("Model information unavailable")
    else:
        st.markdown(f"##### Tested on {m['oot']['n']:,} customers who applied after the model was built")
        dec = next((x for x in m["bands_oot"] if x["decision"] == "decline"), {})
        ref = next((x for x in m["bands_oot"] if x["decision"] == "refer"), {})
        kp = [(f"{m['oot']['gini'] * 100:.1f}", f"risk-ranking score (Gini); the bank's current model scores {m['benchmark_gini'] * 100:.1f}"),
              (f"{m['top_decile_bad_rate']:.0%} vs {m['bottom_decile_bad_rate']:.1%}", "fall behind: riskiest 10% vs safest 10% of customers"),
              (f"{dec.get('bad_capture', 0):.0%}", "of late payers are in the 10% the model would decline"),
              (f"{m['top3_decile_bad_capture']:.0%}", "of late payers are in the riskiest 30% (decline + refer)")]
        for col, (big, small) in zip(st.columns(4), kp):
            col.markdown(f'<div class="kpi"><strong class="n">{big}</strong><span class="muted">{small}</span></div>', unsafe_allow_html=True)
        st.write("")
        d = artifact("oot_deciles.csv")
        if d is not None:
            d = d.sort_values("decile")
            d["group"] = d["decile"].map(lambda x: f"{(x - 1) * 10}-{x * 10}%")
            d["late payers per 100"] = (d["bad_rate"] * 100).round(1)
            st.markdown("**Share of customers who fell behind, from safest to riskiest 10% group**")
            st.altair_chart(alt.Chart(d).mark_bar(cornerRadiusEnd=4, color="#6366f1").encode(
                x=alt.X("group:N", sort=None, title="Customers ranked by score (safest → riskiest)"),
                y=alt.Y("late payers per 100:Q", title="Late payers per 100 customers"),
                tooltip=["group", "late payers per 100", "customers"]).properties(height=260), width="stretch")
        bands = pd.DataFrame(m["bands_oot"])
        if not bands.empty:
            bands["Decision"] = bands["decision"].map(lambda x: DECISIONS[x][0])
            bands["Customers"] = bands["share"].map("{:.0%}".format)
            bands["Late payers per 100"] = (bands["bad_rate"] * 100).round(1)
            bands["Share of all late payers"] = bands["bad_capture"].map("{:.0%}".format)
            st.markdown("**What the decision policy does on later customers**")
            st.dataframe(bands[["Decision", "Customers", "Late payers per 100", "Share of all late payers"]], hide_index=True, width="stretch")

    st.markdown("##### Health check")
    drift, decision = artifact("drift_summary.json"), artifact("retraining_decision.json")
    if drift:
        if decision and decision.get("triggered"):
            st.markdown(f"""<div class="card" style="background:#fff4e0"><b>🟠 New applicants look different.</b> The latest batch
                shifted from the customers the model learned from (customers declined: {drift['decision_mix_reference']['decline']:.0%} →
                {drift['decision_mix_current']['decline']:.0%}), so the model was <b>automatically retrained and re-checked</b>
                (now version {decision.get('production_version', '-')}).</div>""", unsafe_allow_html=True)
        else:
            st.markdown('<div class="card" style="background:#e8f5e9"><b>🟢 All normal.</b> New applicants look like the ones the model learned from.</div>', unsafe_allow_html=True)

    with st.expander("For data scientists: model comparison, test details and drift"):
        if m:
            st.markdown(f"Production model **{MODEL_NAMES.get(m['selected_model'], m['selected_model'])}** (registry version "
                        f"{m.get('production_alias_version', '-')}), chosen by {m['selection_metric']}. Out-of-time Gini **{m['oot']['gini']:.3f}** "
                        f"(95% bootstrap CI {m['oot_gini_95ci'][0]:.3f} to {m['oot_gini_95ci'][1]:.3f}), KS {m['oot']['ks']:.3f}, "
                        f"rank-order breaks {m['rank_order_breaks']}, score PSI development vs OOT {m['score_psi_dev_vs_oot']:.3f}. "
                        f"Model trained on: **{m['data_source']} data**.")
        comp = artifact("model_comparison.csv")
        if comp is not None:
            comp["model"] = comp["model"].map(lambda n: MODEL_NAMES.get(n, n))
            comp = comp.rename(columns={"model": "Model", "cv_gini": "CV Gini", "cv_ks": "CV KS", "cv_pr_auc": "CV PR-AUC", "cv_cv_gini_fold_std": "Fold std"})
            st.dataframe(comp[["Model", "CV Gini", "CV KS", "CV PR-AUC", "Fold std"]], hide_index=True, width="stretch",
                         column_config={"Model": st.column_config.TextColumn(width="large")})
        if drift:
            st.markdown(f"Score PSI **{drift['score_psi']}**, features drifted **{drift['features_drifted']}/{drift['features_checked']}**. "
                        f"Reasons: {'; '.join((decision or {}).get('reasons', [])) or 'none'}.")
    st.caption(f"Service: {API_URL}")
