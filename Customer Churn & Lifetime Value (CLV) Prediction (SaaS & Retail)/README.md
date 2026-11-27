# ChurnPulse-CLV

An end-to-end customer analytics pipeline built for retail e-commerce. I built this project to move beyond basic classification models and explore probabilistic modeling for non-contractual customer behavior. It uses the [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii) to predict customer lifetime value (CLV), churn risk, and future purchase frequency using BG/NBD and Gamma-Gamma models. Monetary values are in British pounds (GBP), as provided by the source data.

The project is structured as a modular Python application featuring a clean ETL pipeline, a FastAPI REST backend for on-demand predictions, and an interactive Streamlit dashboard for business stakeholders.

## Repository Structure

```
customer-clv-pipeline/
├── api/
│   └── main.py              # FastAPI backend serving on-demand predictions
├── app/
│   └── dashboard.py         # Streamlit executive UI & prescriptive engine
├── src/
│   ├── evaluate.py          # Temporal holdout evaluation
│   ├── models/
│   │   └── clv_bgnbd.py     # Wrapper class for BG/NBD & Gamma-Gamma models
│   └── data_pipeline.py     # Robust data cleaning, preprocessing & RFM conversion
├── tests/                   # Focused data, model, evaluation & API tests
├── online_retail_II.csv     # UCI transactional dataset (~94.9 MB)
├── README.md                # Project documentation
└── requirements.txt         # Project dependencies
```

## Technical Approach

1. **Data Ingestion & Hygiene (`data_pipeline.py`):**
   * Loads the raw retail transactional dataset, dropping unassigned customer records.
   * Cleans out invoice cancellations (refunds starting with `'C'`, non-positive quantities, and zero/negative prices).
   * Filters out non-product administrative stock codes (like `POST` postage fees and manual adjustments) so monetary values are not distorted.
   * Aggregates line items into invoice baskets, then combines invoices from the same customer and calendar day into one purchase occasion for RFM modeling. RFM features are cut off at the requested observation date to prevent future transactions from leaking into model inputs.

2. **Probabilistic Modeling (`clv_bgnbd.py`):**
   * **BG/NBD Model:** Predicts repeat purchase frequency, latent active status, and probability of no purchase in the next prediction window. One-time buyers receive positive model-based forecasts without passing the unstable zero-frequency case to the library's hypergeometric implementation.
   * **Gamma-Gamma Model:** Estimates average monetary value independently of transaction frequency. If the fit does not converge or implies an invalid population mean, the pipeline warns and uses the empirical repeat-customer mean instead.
   * **Risk explanation:** Reports days since the last purchase and compares that gap with the customer's historical average purchase interval. This is an observable behavior signal, not a causal explanation of why a customer may leave. One-time buyers are identified separately because their repeat cadence is unknown.

3. **Backend API (`api/main.py`):**
   * Built with FastAPI and Pydantic to validate customer metrics and return 90-day purchase, latent activity, no-purchase probability, and CLV predictions. Data loading and model fitting happen once during application startup rather than when the module is imported.

4. **Executive Dashboard (`app/dashboard.py`):**
   * An interactive Streamlit cockpit displaying high-level metrics, a value versus churn risk scatter plot (Plotly), and an automated recommendation engine for customer retention.

## Getting Started Locally

### 1. Clone and Set Up Virtual Environment
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\Activate.ps1
# On Mac/Linux:
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the FastAPI Server
```bash
uvicorn api.main:app --reload
```
The API documentation will be live at `http://127.0.0.1:8000/docs`.

### 4. Run the Streamlit Dashboard
Open a separate terminal window, activate your virtual environment, and launch the app:
```bash
streamlit run app/dashboard.py
```

## Tech Stack

* Python 3.10+
* FastAPI & Uvicorn (API Backend)
* Streamlit & Plotly (Interactive UI & Visualizations)
* Lifetimes & Scikit-Learn (Probabilistic ML Models)
* Pandas & NumPy (ETL & Data Wrangling)

## Interpreting Non-Contractual Churn

Retail customers do not explicitly cancel, so churn is a latent state rather than a directly observed event. The model exposes two different probabilities:

* **`p_churn` (`1 - P(alive)`):** estimated probability that the customer had already become inactive by the observation date. For a one-time buyer, BG/NBD assigns this probability as zero because no repeat-purchase history provides evidence of dropout; this does not mean they are certain to buy again.
* **`p_no_purchase`:** BG/NBD probability of zero purchases during the next prediction window. This combines the estimated probability of already being inactive with the probability that an active customer's next purchase occurs after the window.

The dashboard uses `p_no_purchase` for next-90-day risk ranking. Its purchase-history explanation is not a causal explanation.

To turn risk into a retention program:

1. Define an operational inactivity window using purchase cycles in your data (for example, a multiple of the typical reorder interval), rather than choosing an arbitrary universal number of days.
2. Evaluate predictions with a time-based holdout: use earlier transactions to score customers, then check whether they make another purchase in a later observation window. Do not randomly split individual transaction rows.
3. Rank customers by risk and expected value, then test retention actions with a randomized control group. Measure incremental repeat purchases and profit, not just whether contacted customers return.

Useful customer-level warning signals include a longer-than-usual gap since the last order and having only one observed order. These signals support prioritization, but transaction history alone cannot establish causes such as price, product quality, or customer service.

## Validation and Reproducibility

Before RFM conversion, the loader excludes exact duplicate rows, records without a Customer ID, cancellations and non-positive quantities, zero or negative prices, invalid timestamps, and known non-product stock codes. The original UCI export contains 243,007 missing Customer IDs and 4,382 missing descriptions; customer-level modeling requires a Customer ID, while missing descriptions do not affect the transaction and revenue fields used in RFM construction.

Run focused tests with:

```bash
pytest -q
```

Run a single 90-day temporal holdout evaluation with:

```bash
python -m src.evaluate
```

Run three consecutive 90-day holdouts with:

```bash
python -m src.evaluate --rolling
```

The evaluator uses transactions on or before each observation date to build RFM features, then measures purchase, discounted revenue, and no-purchase probability over the following 90 days. Rolling mode covers three consecutive, non-overlapping windows and reports per-window results plus the mean, minimum, and maximum of each metric. This helps expose seasonal variation; it does not replace a final untouched test period or prove production performance.

The single holdout (observation date 2011-09-10), with repeat purchase occasions counted by customer-day, reports:

* 90-day purchase MAE: **0.69**
* 90-day purchase RMSE: **1.20**
* 90-day discounted revenue MAE: **£416.45**
* Actual 90-day no-purchase rate: **56.5%**; mean predicted probability: **64.7%**
* ROC-AUC for no purchase in the next 90 days: **0.80**
* Brier score for no purchase in the next 90 days: **0.186**

The rolling evaluation reports:

| Observation date | Holdout end | Actual no-purchase | Mean predicted | ROC-AUC | Brier | Purchase MAE | Discounted revenue MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| 2011-03-14 | 2011-06-12 | 64.5% | 58.7% | 0.788 | 0.174 | 0.64 | £292.40 |
| 2011-06-12 | 2011-09-10 | 67.9% | 62.0% | 0.823 | 0.155 | 0.58 | £283.54 |
| 2011-09-10 | 2011-12-09 | 56.4% | 64.7% | 0.800 | 0.186 | 0.69 | £416.45 |
| **Window mean** | — | **63.0%** | **61.8%** | **0.804** | **0.171** | **0.64** | **£330.80** |

The window means hide seasonal calibration differences: the baseline underpredicts no-purchase in the first two windows and overpredicts it in the autumn/holiday window. AUC stays near 0.79–0.82, indicating fairly consistent ranking, but these results do not establish stable probability calibration.

The predicted 90-day CLV is compared with realized 90-day revenue discounted at the same monthly rate. The ROC-AUC and Brier score evaluate the operational target (no purchase in the next 90 days), not directly observed latent churn. Treat all results as an experimental baseline, not evidence of production-ready performance.

The raw dataset is included in this repository for convenience and is close to GitHub's 100 MB per-file limit. Its source is UCI; consult the dataset page for attribution and terms.