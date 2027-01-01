# ChurnPulse-CLV

An end-to-end customer analytics pipeline built for retail e-commerce. I built this project to move beyond basic classification models and explore probabilistic modeling for non-contractual customer behavior. It uses the [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii) to predict customer lifetime value (CLV), churn risk, and future purchase frequency using BG/NBD and Gamma-Gamma models. Monetary values are in British pounds (GBP), as provided by the source data.

The project is structured as a modular Python application featuring a clean ETL pipeline, a FastAPI REST backend for on-demand predictions, and an interactive Streamlit dashboard for business stakeholders.

## Repository Structure

```
customer-clv-pipeline/
├── .github/workflows/tests.yml  # Runs the tests on every push
├── api/
│   └── main.py              # FastAPI backend serving on-demand predictions
├── app/
│   └── dashboard.py         # Streamlit executive UI & prescriptive engine
├── src/
│   ├── campaign.py          # Campaign planner: who to contact, cost & A/B test size
│   ├── challenger.py        # Gradient-boosting comparison on the same holdouts
│   ├── evaluate.py          # Temporal holdout evaluation, baselines & README tables
│   ├── predictions.py       # Builds and saves predictions for the dashboard
│   ├── seasonality.py       # Optional same-season-last-year correction
│   ├── segments.py          # Customer segments for recommended actions
│   ├── models/
│   │   ├── bgnbd.py         # BG/NBD & Gamma-Gamma models (likelihood, fitting, forecasts)
│   │   └── clv_bgnbd.py     # Pipeline class: validation, predictions & CLV
│   └── data_pipeline.py     # Robust data cleaning, preprocessing & RFM conversion
├── artifacts/predictions.csv  # Saved predictions used by the dashboard
├── tests/                   # Focused data, model, evaluation & API tests
├── online_retail_II.csv     # UCI transactional dataset (~94.9 MB)
├── README.md                # Project documentation
└── requirements.txt         # Project dependencies
```

## Technical Approach

1. **Data Ingestion & Hygiene (`data_pipeline.py`):**
   * Loads the raw retail transactional dataset, dropping unassigned customer records.
   * Nets cancellations (invoices starting with `'C'`) against the earlier sale they reverse, matching on customer and product. Fully cancelled orders are removed and partly cancelled orders keep only their remaining value. Manual credits are matched only when customer, day, and exact line value agree. Matching is inferred because the source has no link between a cancellation and its order; unmatched cancellations are ignored.
   * Removes other non-positive quantities and zero/negative prices.
   * Filters out non-product administrative stock codes (like `POST` postage fees and manual adjustments) so monetary values are not distorted.
   * Aggregates line items into invoice baskets, then combines invoices from the same customer and calendar day into one purchase occasion for RFM modeling. RFM features are cut off at the requested observation date to prevent future transactions from leaking into model inputs.

2. **Probabilistic Modeling (`clv_bgnbd.py`):**
   * **BG/NBD Model:** Predicts repeat purchase frequency, latent active status, and probability of no purchase in the next prediction window. The model is implemented in `bgnbd.py` from the published likelihood, fitted from several starting points. It replaced the `lifetimes` package, which returned NaN forecasts on short histories. Forecasts use a stable series that agrees with the usual hypergeometric formula and also covers one-time buyers.
   * **Gamma-Gamma Model:** Estimates average monetary value independently of transaction frequency. If the fit does not converge or implies an invalid population mean, the pipeline warns and uses the empirical repeat-customer mean instead.
   * **Risk explanation:** Reports days since the last purchase and compares that gap with the customer's historical average purchase interval. This is an observable behavior signal, not a causal explanation of why a customer may leave. One-time buyers are identified separately because their repeat cadence is unknown.

3. **Backend API (`api/main.py`):**
   * Built with FastAPI and Pydantic to validate customer metrics and return 90-day purchase, latent activity, no-purchase probability, and CLV predictions. `probability_already_inactive` and `p_active` are `null` for one-time buyers, because BG/NBD cannot estimate dropout from a single purchase. Data loading and model fitting happen once during application startup rather than when the module is imported.

4. **Executive Dashboard (`app/dashboard.py`):**
   * An interactive Streamlit cockpit displaying high-level metrics, a value versus churn risk scatter plot (Plotly), and rule-based retention suggestions. A "VIP high risk" customer is in the top 20% by *past* repeat spend and has more than a 60% chance of no purchase in the next 90 days. Past spend is used because predicted CLV falls as risk rises.

5. **Campaign Planner (`campaign.py`):**
   * Selects customers to contact within a budget, given a contact cost, offer value, and margin. It targets customers who are probably still active but unlikely to buy soon (`p_no_purchase - p_churn`), and charges the offer to customers who would have bought anyway.
   * The success rate is an assumption, because the dataset contains no campaigns. The planner therefore also reports the break-even success rate and the A/B test size needed to measure the effect. One-time buyers are excluded by default, because BG/NBD cannot tell which of them have already left.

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

### 5. Deploy the Dashboard (Optional)
Save the predictions first, so the hosted app does not need to load the raw dataset or fit models:
```bash
python -m src.predictions
```
Commit `artifacts/predictions.csv`, then create an app on Streamlit Community Cloud with `app/dashboard.py` as the main file. Rerun the command after changing the data or model, because the dashboard uses the saved file whenever it exists.

## Tech Stack

* Python 3.12 (tested version)
* FastAPI & Uvicorn (API Backend)
* Streamlit & Plotly (Interactive UI & Visualizations)
* SciPy & Scikit-Learn (Probabilistic & ML Models)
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

Before RFM conversion, the loader excludes exact duplicate rows, records without a Customer ID, non-positive quantities, zero or negative prices, invalid timestamps, and known non-product stock codes. Cancellations are matched to earlier sales and netted off rather than simply dropped. The original UCI export contains 243,007 missing Customer IDs and 4,382 missing descriptions; customer-level modeling requires a Customer ID, while missing descriptions do not affect the transaction and revenue fields used in RFM construction.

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

The evaluator uses transactions on or before each observation date to build RFM features, then measures purchase, discounted revenue, and no-purchase probability over the following 90 days. Training features use only cancellations made by the observation date, while holdout outcomes are net of all recorded cancellations of holdout orders. Rolling mode covers three consecutive, non-overlapping windows and reports per-window results plus the mean, minimum, and maximum of each metric. This helps expose seasonal variation; it does not replace a final untouched test period or prove production performance.

Regenerate the tables below with:

```bash
python -m src.evaluate --update-readme
```

<!-- results:start -->
**Accuracy against simple baselines**

| Observation date | Actual no-purchase | Mean predicted | ROC-AUC | ROC-AUC, recency only | Brier | Purchase MAE | MAE, always predict 0 | Discounted revenue MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011-03-14 | 64.6% | 58.7% | 0.788 | 0.735 | 0.174 | 0.64 | 0.68 | £282.64 |
| 2011-06-12 | 67.9% | 62.1% | 0.823 | 0.778 | 0.155 | 0.58 | 0.63 | £274.29 |
| 2011-09-10 | 56.5% | 64.8% | 0.801 | 0.763 | 0.186 | 0.69 | 0.94 | £375.64 |
| **Mean** | 63.0% | 61.9% | 0.804 | 0.758 | 0.171 | 0.64 | 0.75 | £310.86 |

**Share of the next 90 days' revenue from the selected 10% of customers**

| Observation date | Top 10% by model | Top 10% by past repeat spend | Best possible |
|---|---:|---:|---:|
| 2011-03-14 | 60.1% | 58.6% | 73.2% |
| 2011-06-12 | 66.1% | 64.7% | 78.2% |
| 2011-09-10 | 60.1% | 59.6% | 71.5% |
| **Mean** | 62.1% | 61.0% | 74.3% |

**Optional seasonal correction**

| Observation date | Forecast / actual | Seasonal forecast / actual | Brier | Seasonal Brier | Purchase MAE | Seasonal purchase MAE |
|---|---:|---:|---:|---:|---:|---:|
| 2011-03-14 | 1.25 | 1.32 | 0.174 | 0.175 | 0.64 | 0.65 |
| 2011-06-12 | 1.23 | 1.11 | 0.155 | 0.153 | 0.58 | 0.56 |
| 2011-09-10 | 0.77 | 1.01 | 0.186 | 0.179 | 0.69 | 0.71 |
<!-- results:end -->

What the results show:

* **Ranking is the main strength.** ROC-AUC beats ranking by days since the last purchase in every window.
* **Purchase counts are only modestly better** than always predicting zero in the first two windows.
* **The model adds little for picking top spenders.** Its top 10% captures about 60-66% of the next 90 days' revenue, but simply ranking by past repeat spend comes within about 1.5 percentage points.
* **Seasonality is a real weakness.** The model forecasts too many purchases in the first two windows and too few in the autumn/holiday window.

### Optional seasonal correction

`src/seasonality.py` refits the model as of one year earlier, compares that forecast with what happened, and scales the current forecast by the ratio. It uses only data known at the observation date. It improves total forecasts in two of three windows and makes the first slightly worse, and it raises purchase MAE in the autumn window. With only one earlier year to learn from, it is off by default and offered as a scenario in the dashboard.

## Why Not Just Use Machine Learning?

`src/challenger.py` tests this directly. A gradient-boosting model with 24 features (recent activity, spend, purchase rhythm, product variety, cancellations, season, and purchases in the same window last year) is trained on monthly snapshots of past customers, and compared with BG/NBD on the same three holdouts. A hybrid also receives the BG/NBD outputs as features. Every training label ends by the test's observation date, and settings were fixed in advance rather than tuned on the holdouts.

```bash
python -m src.challenger --update-readme
```

<!-- comparison:start -->
| Observation date | Model | ROC-AUC | AUC gain (95% interval) | Brier | Purchase MAE | Forecast / actual | Revenue MAE | Top 10% revenue share |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2011-03-14 | BG/NBD | 0.788 | — | 0.174 | 0.64 | 1.25 | £282.64 | 60.0% |
| 2011-03-14 | Boosting | 0.785 | -0.011 to +0.004 | 0.178 | 0.61 | 1.05 | £459.17 | 59.9% |
| 2011-03-14 | Hybrid | 0.785 | -0.011 to +0.004 | 0.177 | 0.61 | 0.99 | £459.74 | 59.5% |
| 2011-06-12 | BG/NBD | 0.823 | — | 0.155 | 0.58 | 1.23 | £274.29 | 66.1% |
| 2011-06-12 | Boosting | 0.825 | -0.003 to +0.007 | 0.149 | 0.52 | 0.90 | £247.95 | 66.8% |
| 2011-06-12 | Hybrid | 0.825 | -0.003 to +0.007 | 0.149 | 0.52 | 0.92 | £251.97 | 67.4% |
| 2011-09-10 | BG/NBD | 0.801 | — | 0.186 | 0.69 | 0.77 | £375.64 | 60.1% |
| 2011-09-10 | Boosting | 0.802 | -0.005 to +0.006 | 0.180 | 0.69 | 0.83 | £375.74 | 60.1% |
| 2011-09-10 | Hybrid | 0.803 | -0.003 to +0.007 | 0.180 | 0.69 | 0.75 | £378.70 | 60.1% |
<!-- comparison:end -->

* **Ranking is effectively a tie.** The AUC intervals for boosting and the hybrid include zero in every window.
* **Boosting predicts the size of demand better** in the first two windows: its purchase totals are closer to reality and its purchase error is lower.
* **Boosting is less stable on revenue.** Its revenue error is much higher in the first window, which has the least training history.

BG/NBD therefore remains the main model: it ranks customers equally well with four parameters, needs no labeled history, and separates "already left" from "quiet for now", which the campaign planner needs. The intervals describe customer sampling only, not variation between seasons, and three windows from one retailer cannot settle the question in general.

The predicted 90-day CLV is compared with realized 90-day revenue discounted at the same monthly rate. The ROC-AUC and Brier score evaluate the operational target (no purchase in the next 90 days), not directly observed latent churn. Treat all results as an experimental baseline, not evidence of production-ready performance.

The raw dataset is included in this repository for convenience and is close to GitHub's 100 MB per-file limit. Its source is UCI; consult the dataset page for attribution and terms.