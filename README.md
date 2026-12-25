# Credit Risk Scoring: End-to-End Data Science and MLOps

[![ci](https://github.com/asiddiqha/credit-risk-scoring-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/asiddiqha/credit-risk-scoring-mlops/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.13-blue)
![MLflow](https://img.shields.io/badge/MLflow-3.1-0194E2)
![FastAPI](https://img.shields.io/badge/FastAPI-0.128-009688)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED)

Scores credit card customers by their risk of falling **30+ days past due**, turns the probability into a **scorecard score**, an **approve / refer / decline** decision and the **reasons behind it**, and monitors itself once deployed.

📄 **Full project report (PDF):** [Credit_Risk_Scoring_Report.pdf](Credit_Risk_Scoring_Report.pdf)

## The problem it solves in production

- **Problem:** about 4 in 100 of the bank's card customers fall 30+ days behind. Its existing model ranks risk with a Gini of 37.9, but a bank also needs a score it can explain to customers and regulators, cut-offs it can act on, and a way to notice when new applicants stop looking like the old ones.
- **Objective:** combine the application form with the customer's credit-bureau history (accounts, monthly repayment records, recent enquiries) into one score at application time, with clear decisions and reasons, served through an API and monitored for stability.
- **Outcome on later customers (out-of-time test, Nov-Dec 2015):** Gini **37.3** (95% CI 31.7 to 42.5), level with the bank's 37.9 benchmark. The riskiest 10% of customers go bad **9 times as often** as the safest 10% (9.3% vs 1.0%), and the riskiest 30% contain **53%** of all late payers.

## Privacy first

The brief said the application data was anonymised because the columns were renamed `feature_1` to `feature_79`. A value-level scan showed otherwise: dates of birth, PAN numbers, phone numbers, email domains and PIN codes were still in the data.

- **Policy as code** (`config.py`, enforced in `src/data_prep.py`): direct identifiers are dropped; PIN codes are generalised to a 2-digit postal zone; the pipeline **refuses to run** if the scan finds an identifier-like column the policy does not cover.
- **In production too:** the API drops identifier fields from every request before scoring and reports which ones it removed.
- **The real data never leaves my machine.** This repo ships a **synthetic look-alike** (`data/synthetic/`, built by `src/synthetic.py`): same tables, formats and code lists; bureau histories taken from two different random customers per synthetic person; application fields sampled column by column; identifiers replaced by fake values in the right format. No synthetic row matches a real one.
- **Numbers and figures** in this README, the notebooks and the report come from the real data (executed locally, aggregates only). The model committed in `artifacts/` and served by Docker is trained on the synthetic data, so everything here runs end to end for anyone.

![Streamlit: decline decision with reasons](screenshots/streamlit_decline.png)

## Results (real data)

| Stage | Outcome |
|---|---|
| Data | 23,896 customers, 4.2% bad; 183,928 bureau accounts (after removing 2,401 duplicates), 413,188 enquiries |
| Privacy | 15 identifier-like columns found by value; dropped or generalised; 79 application columns -> 55 usable |
| Validation design | develop on Apr-Oct 2015 (16,180 customers, 5-fold CV), **test once out-of-time** on Nov-Dec 2015 (7,716 customers, 329 bad) |
| Feature engineering | payment-history strings parsed month by month (DPD, write-off codes, recency), utilisation, account mix and ages, enquiry recency windows; 106 raw columns -> 226 model features |
| Feature selection | IV / WOE, univariate Gini, mutual information, RFECV, Lasso, LightGBM gain, permutation importance, PCA; consensus + ablation picked the top 60 features |
| Tuning | Optuna TPE, CV Gini on the development window, 65 trials logged to MLflow |
| Model selection (5-fold CV Gini) | 9 candidates; **tuned LightGBM on 60 selected features 0.375** (tuned LightGBM 0.366, tuned XGBoost 0.362, logistic regression 0.352, WOE scorecard 0.299) |
| Out-of-time test | Gini **0.373** (95% CI 0.317 to 0.425), KS 0.316, one small rank-order break, score PSI dev vs OOT 0.09 (stable) |
| Credit policy | score = 600 at 50:1 odds, PDO 20; cut-offs from development scores; on later customers approved applicants go bad at 2.4% vs 4.3% overall, and the decline band holds 31% of late payers |
| Monitoring | later applications: score PSI 0.10, no trigger, but two application fields started being filled in (a data-capture change worth a human look); simulated credit stress: score PSI 0.64, decline share 9% -> 29%, retraining triggered, version 2 registered and promoted |
| CI | 12 tests (API contract, privacy screen, leakage-safe features, score scaling, metrics) -> Docker build -> container smoke test, on every push |

## Notebooks (executed on the real data)

| # | Notebook | What it covers |
|---|---|---|
| 01 | `01_Data_Understanding_Privacy_and_Quality` | tables and keys, monthly bad rate, value-level privacy scan and policy, structural missingness, payment-history codes, date leakage check |
| 02 | `02_Statistical_Analysis` | bad rate by key signals with Wilson CIs, Mann-Whitney / rank-biserial / KS with BH correction, chi-square and Cramér's V, skewness, Pearson vs Spearman |
| 03 | `03_Anomaly_Detection` | z-score, modified z, IQR, Isolation Forest vs LOF, Fisher test on flagged customers, Jaccard agreement |
| 04 | `04_Feature_Engineering_and_Selection` | bureau aggregation, Information Value, RFECV, Lasso path, gain, permutation, PCA, consensus, ablation |
| 05 | `05_Model_Development_Tuning_and_Evaluation` | Optuna search, 9-model comparison, out-of-time Gini with bootstrap CI vs benchmark, KS, deciles, calibration, MLflow registry |
| 06 | `06_Scorecard_Credit_Policy_and_Explainability` | score scaling, good vs bad score distributions, approval vs bad-rate trade-off, decision bands, SHAP, WOE tables |
| 07 | `07_Deployment_Monitoring_and_Retraining` | API calls, score and feature PSI on two batches, decision-mix shift, retraining decision and audit record |

## Architecture

```
 3 raw tables ─► privacy screen ─► customer-level features (bureau history, enquiries, application fields)
                                         │
             development window (Apr-Oct) │ out-of-time test (Nov-Dec)
                                         ▼
   feature selection ─► Optuna tuning ─► 9 candidates (5-fold CV Gini) ─► OOT test once ─► scorecard + cut-offs
                                         │
                       MLflow tracking + registry (@production, promotion gate)
                                         │
            FastAPI /score (raw inputs, identifiers dropped, SHAP reasons) ─► Docker ─► Streamlit UI
                                         ▲
   weekly GitHub Actions: score PSI, feature PSI, decision mix, Evidently ─► retraining decision ─► retrain
```

## Screenshots

| Streamlit: approve decision | Streamlit: how well it works, in business terms |
|---|---|
| ![approve](screenshots/streamlit_approve.png) | ![performance](screenshots/streamlit_performance.png) |

| MLflow: candidate runs | MLflow Model Registry (`@production`) |
|---|---|
| ![runs](screenshots/mlflow_runs.png) | ![registry](screenshots/mlflow_registry.png) |

### FastAPI (Swagger UI at `/docs`)

| Endpoints | Live `/score` call: decision, cut-offs and reasons |
|---|---|
| ![swagger endpoints](screenshots/swagger_endpoints.png) | ![swagger score](screenshots/swagger_score.png) |

### GitHub Actions CI

Every push runs the tests on the synthetic data, then builds the Docker image and scores a demo customer inside the container.

![GitHub Actions CI](screenshots/github_actions_ci.png)

Screenshots show the model trained on the real data; the demo customers in the app are synthetic.

## Repository layout

```
├── app.py                        # FastAPI: /health, /model-info, /score, /score/batch
├── streamlit_app.py              # business-facing UI (calls the API)
├── config.py                     # data source, privacy policy, splits, scorecard scaling, MLflow
├── src/
│   ├── data_prep.py              # loading, privacy screen, customer table, splits, preprocessing
│   ├── features.py               # payment-history parser, bureau account and enquiry features
│   ├── woe.py                    # WOE binning, Information Value, WOE encoder
│   ├── stats_analysis.py         # tests, effect sizes, intervals, bootstrap
│   ├── anomaly.py                # z / modified z / IQR, Isolation Forest, LOF
│   ├── feature_selection.py      # IV, filter, RFECV, Lasso, gain, permutation, PCA, consensus, ablation
│   ├── tune.py                   # Optuna + MLflow nested runs
│   ├── train.py                  # candidates, CV selection, OOT test, bands, registry, promotion gate
│   ├── evaluate.py               # Gini, KS, deciles, calibration, score scaling, decision bands
│   ├── explain.py                # SHAP / coefficient reasons in plain language
│   ├── synthetic.py              # privacy-safe synthetic look-alike of the three tables
│   ├── sample_customers.py       # synthetic demo customers for the app, tests and CI
│   ├── generate_current_batch.py # monitoring batches (later applications, credit stress)
│   ├── monitoring.py             # score PSI, feature PSI, KS, chi-square, Evidently
│   └── retrain.py                # multi-signal retraining decision + audit record
├── data/synthetic/               # committed synthetic tables (real data is git-ignored)
├── artifacts/                    # model and outputs trained on the synthetic data
├── notebooks/                    # 01-07, executed on the real data
├── tests/                        # pytest suite
├── Dockerfile, .github/workflows/ (ci, drift-monitoring, retrain)
```

## Run it

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                                    # uses the synthetic data
uvicorn app:app --port 8000                                  # API, docs at http://127.0.0.1:8000/docs
streamlit run streamlit_app.py                               # UI (second terminal)
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
docker build -t credit-risk-api . && docker run -p 8000:8000 credit-risk-api
```

Rebuild everything on the synthetic data: `python -m src.feature_selection && python -m src.tune && python -m src.train`.
With the original files in `data/raw/`, the same commands run on the real data and write to `artifacts_real/` and `mlflow_real.db` (both git-ignored).

## Limitations

- The benchmark (37.9) comes from the brief, which does not say how it was measured; the comparison is indicative, and the confidence interval (31.7 to 42.5) is wide because the test holds 329 bad customers.
- Application fields are named by number because their meaning was withheld, so some reasons ("application field 7") are less useful to a credit officer than bureau-based ones.
- Predicted PDs are somewhat too extreme in the outer deciles; a recalibration step on recent data would be needed before using them for pricing or provisioning.
- The bad rate rose over 2015 and the November-December population was riskier; in production, cut-offs would be reviewed regularly against the approval and bad-rate targets.
- The synthetic data keeps the structure and the broad relationships but not the full joint distribution, so the synthetic model's scores (Gini about 0.63 CV) are not comparable with the real results.
