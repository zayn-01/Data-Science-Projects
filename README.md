# Data Science Projects

[![CI](https://github.com/zayn-01/Data-Science-Projects/actions/workflows/ci.yml/badge.svg)](https://github.com/zayn-01/Data-Science-Projects/actions/workflows/ci.yml)

End-to-end machine learning projects by **Zain Shahzad**, M.Sc. Artificial Intelligence student at BTU Cottbus-Senftenberg. They cover the full path from data preparation and modeling to evaluation on held-out data, APIs, and dashboards. Tests run automatically on every push.

[LinkedIn](https://www.linkedin.com/in/zain-shahzad-de/)

## Projects

| Project | Question it answers | Key result | Main tools |
| :--- | :--- | :--- | :--- |
| **[Customer Churn & Lifetime Value](<./Customer Churn & Lifetime Value (CLV) Prediction (SaaS & Retail)>)** | Which customers won't buy in the next 90 days, and what are the others worth? | 0.804 mean ROC-AUC across three time-based holdouts | Lifetimes (BG/NBD, Gamma-Gamma), SciPy, Plotly |
| **[IEEE-CIS Fraud Detection](<./IEEE-CIS Fraud Detection System>)** | How likely is a transaction to be fraud, and why? | 0.888 ROC-AUC and 0.470 PR-AUC on 88,581 later transactions (3.48% fraud) | XGBoost, SHAP, Scikit-learn, Docker |
| **[Campaign Uplift Engine](<./campaign-uplift-engine>)** | Which customers visit *because of* an email? | Women's campaign: Qini-AUC 0.0045 (95% CI 0.0024 to 0.0065, S-Learner). Men's campaign: no clear ranking signal | LightGBM, EconML, Scikit-learn |

## Running a Project

Open a project's folder and follow its `README.md`. It covers setup, data, tests, method, and limitations.
