# Data Science Projects

A collection of end-to-end data science, machine learning, and analytics projects.

## Projects

| Project | Description | Tech Stack |
| :--- | :--- | :--- |
| **[Customer Churn & Lifetime Value (CLV) Prediction](<./Customer Churn & Lifetime Value (CLV) Prediction (SaaS & Retail)>)** | Probabilistic CLV, latent churn, and 90-day purchase forecasting on retail transactional data using BG/NBD and Gamma-Gamma models, served via FastAPI and Streamlit. | Python, Lifetimes, SciPy, FastAPI, Streamlit, Plotly |
| **[IEEE-CIS Fraud Detection System](<./IEEE-CIS Fraud Detection System>)** | Calibrated XGBoost fraud-scoring system trained on the IEEE-CIS dataset, with temporal validation, native TreeSHAP explanations, FastAPI endpoints, batch scoring, and a Streamlit dashboard. Achieved 0.888 ROC-AUC and 0.470 PR-AUC on the temporal holdout. | Python, XGBoost, Scikit-learn, FastAPI, Streamlit, SHAP, Docker |
| **[Campaign Uplift Engine](<./Campaign Uplift Engine>)** | S/T/X-learner uplift models estimating heterogeneous effects of randomized email campaigns, with profile-grouped holdout evaluation and bootstrap confidence intervals, served via FastAPI and Streamlit. Holdout Qini-AUC of 0.0045 (95% CI [0.0024, 0.0065]) for the women's email arm; men's arm interval overlaps zero. | Python, LightGBM, EconML, Scikit-learn, FastAPI, Streamlit, Plotly |

## Running a Project Locally

Each project folder contains its own `README.md` and `requirements.txt`. Open a project directory before installing dependencies or running tests:

```bash
cd "Customer Churn & Lifetime Value (CLV) Prediction (SaaS & Retail)"
pip install -r requirements.txt
pytest -q
```
