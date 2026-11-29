"""
IEEE-CIS Fraud Sentinel — Streamlit control-panel dashboard.

Provides two workflows:
1. **Single Transaction Simulation**: Full IEEE-CIS field coverage (including
   nullable fields & custom email domains), monotonic risk gauge synchronized
   with the API's active thresholds, TreeSHAP log-odds bar chart, and session
   history table.
2. **Batch CSV Scoring**: Upload a CSV of raw transactions (up to 1,000 rows),
   score via ``POST /predict/batch``, inspect summary metrics, and download the
   scored results.
"""

import os

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from app.csv_utils import dataframe_to_records

API_URL = os.getenv("API_URL", "http://localhost:8000")
try:
    DEFAULT_RISK_HIGH = float(os.getenv("RISK_HIGH_THRESHOLD", "0.60"))
except (TypeError, ValueError):
    DEFAULT_RISK_HIGH = 0.60
if not 0.0 <= DEFAULT_RISK_HIGH <= 1.0:
    DEFAULT_RISK_HIGH = 0.60

COMMON_EMAIL_DOMAINS = [
    "gmail.com",
    "yahoo.com",
    "hotmail.com",
    "anonymous.com",
    "outlook.com",
    "aol.com",
    "icloud.com",
    "protonmail.com",
    "comcast.net",
    "live.com",
    "unknown",
    "Other (custom)",
]

REQUIRED_BATCH_COLS = ["TransactionAmt", "TransactionDT", "ProductCD", "card1"]

# ── Page config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="IEEE-CIS Fraud Sentinel | Control Panel",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🛡️ IEEE-CIS Enterprise Fraud Detection & Risk Engine")
st.markdown(
    "Calibrated XGBoost fraud scoring & native TreeSHAP explainability on the "
    "**IEEE-CIS Fraud Detection** dataset."
)


def _auth_headers() -> dict[str, str]:
    key = os.getenv("FRAUD_API_KEY", "")
    return {"X-API-Key": key} if key else {}


@st.cache_data(ttl=30)
def _fetch_health(api_url: str) -> dict | None:
    try:
        res = requests.get(f"{api_url}/health", timeout=3)
        if res.status_code == 200:
            return res.json()
    except Exception:
        pass
    return None


health = _fetch_health(API_URL)
if health:
    c1_m, c2_m, c3_m, c4_m = st.columns(4)
    c1_m.metric("API Status", "🟢 Healthy")
    c2_m.metric("Holdout ROC-AUC", f"{health.get('test_roc_auc') or health.get('val_roc_auc') or 'N/A'}")
    c3_m.metric("Holdout PR-AUC", f"{health.get('test_pr_auc') or 'N/A'}")
    c4_m.metric(
        "Flag / High Cutoffs",
        f"{(health.get('decision_threshold') or 0):.1%} / {(health.get('risk_high_threshold') or DEFAULT_RISK_HIGH):.0%}",
    )
else:
    st.warning(f"Backend API unreachable at `{API_URL}`. Start the API service to run inference.")

# ── Sidebar — single-transaction simulation ──────────────────────────
st.sidebar.header("IEEE-CIS Transaction Simulation")

amount = st.sidebar.number_input("TransactionAmt ($)", min_value=0.0, value=245.50, step=10.0)
product_cd = st.sidebar.selectbox("ProductCD", ["W", "C", "R", "H", "S"], index=1)
hour_sim = st.sidebar.slider("Relative Hour Cycle (0-23)", min_value=0, max_value=23, value=3)
day_sim = st.sidebar.slider("Relative Day Cycle (0-6)", min_value=0, max_value=6, value=5)
st.sidebar.caption(
    "Dataset-relative cycles, not local clock time or calendar weekdays."
)
transaction_dt = (day_sim * 86400) + (hour_sim * 3600)

st.sidebar.subheader("Card & Billing Info")
card1 = st.sidebar.number_input("card1 (Issuer ID)", min_value=0, max_value=30000, value=13926)
card4 = st.sidebar.selectbox(
    "card4 (Network)", ["visa", "mastercard", "discover", "american express", "unknown"]
)
card6 = st.sidebar.selectbox(
    "card6 (Card Type)", ["debit", "credit", "charge card", "debit or credit", "unknown"], index=1
)
addr1_missing = st.sidebar.checkbox("addr1 is missing (null)", value=False)
addr1 = (
    None
    if addr1_missing
    else st.sidebar.number_input("addr1 (Billing Region)", min_value=0.0, max_value=1000.0, value=315.0, step=1.0)
)

st.sidebar.subheader("Identity & Behavioral Counts")
email_choice = st.sidebar.selectbox("P_emaildomain", COMMON_EMAIL_DOMAINS)
if email_choice == "Other (custom)":
    p_email = st.sidebar.text_input("Custom P_emaildomain", value="scranton.edu").strip() or "unknown"
else:
    p_email = email_choice

device_type = st.sidebar.selectbox("DeviceType", ["desktop", "mobile", "unknown"])

c1_missing = st.sidebar.checkbox("C1 is missing (null)", value=False)
c1 = None if c1_missing else st.sidebar.number_input("C1 (Entity Link Count)", min_value=0.0, value=4.0, step=1.0)

c13_missing = st.sidebar.checkbox("C13 is missing (null)", value=False)
c13 = None if c13_missing else st.sidebar.number_input("C13 (Activity Count)", min_value=0.0, value=12.0, step=1.0)

d1_missing = st.sidebar.checkbox("D1 is missing (null)", value=False)
d1 = None if d1_missing else st.sidebar.number_input("D1 (Days Since Prior Txn)", min_value=0.0, value=0.0, step=1.0)

payload = {
    "TransactionAmt": amount,
    "TransactionDT": transaction_dt,
    "ProductCD": product_cd,
    "card1": int(card1),
    "card4": None if card4 == "unknown" else card4,
    "card6": None if card6 == "unknown" else card6,
    "addr1": addr1,
    "P_emaildomain": None if p_email == "unknown" else p_email,
    "DeviceType": None if device_type == "unknown" else device_type,
    "C1": c1,
    "C13": c13,
    "D1": d1,
}

if "tx_history" not in st.session_state:
    st.session_state["tx_history"] = []

tab_single, tab_batch = st.tabs(["🔍 Single Transaction", "📦 Batch CSV Scoring"])

with tab_single:
    col1, col2 = st.columns([1, 1.2])

    with col1:
        st.subheader("Inference Result")
        if st.button("Evaluate Transaction", type="primary"):
            try:
                res = requests.post(
                    f"{API_URL}/predict",
                    json=payload,
                    headers=_auth_headers(),
                    timeout=15,
                )
                if res.status_code == 200:
                    data = res.json()
                    prob = data["fraud_probability"]
                    risk = data["risk_level"]
                    flagged = data["is_flagged"]
                    thresh = data["decision_threshold"]

                    active_high = (
                        float(health.get("risk_high_threshold", DEFAULT_RISK_HIGH))
                        if health
                        else DEFAULT_RISK_HIGH
                    )
                    high_cut = max(active_high, thresh)
                    thresh_pct = round(thresh * 100, 2)
                    high_pct = round(high_cut * 100, 2)

                    steps = [{"range": [0, thresh_pct], "color": "#e8f5e9"}]
                    if high_pct > thresh_pct:
                        steps.append({"range": [thresh_pct, high_pct], "color": "#fff3e0"})
                    steps.append({"range": [high_pct, 100], "color": "#ffebee"})

                    fig = go.Figure(
                        go.Indicator(
                            mode="gauge+number",
                            value=prob * 100,
                            number={"suffix": "%"},
                            title={"text": f"Calibrated Fraud Risk ({risk})"},
                            gauge={
                                "axis": {"range": [0, 100]},
                                "bar": {"color": "#d9534f" if flagged else "#5cb85c"},
                                "steps": steps,
                                "threshold": {
                                    "line": {"color": "#333333", "width": 3},
                                    "thickness": 0.75,
                                    "value": thresh_pct,
                                },
                            },
                        )
                    )
                    fig.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
                    st.plotly_chart(fig, use_container_width=True)

                    if flagged:
                        st.error(
                            f"🚨 **TRANSACTION BLOCKED ({risk})**: Calibrated fraud probability "
                            f"({prob:.1%}) >= decision threshold ({thresh:.1%})."
                        )
                    else:
                        st.success(
                            f"✅ **TRANSACTION APPROVED ({risk})**: Fraud probability "
                            f"({prob:.1%}) < decision threshold ({thresh:.1%})."
                        )

                    st.session_state["last_shap"] = data.get("shap_attributions", {})
                    st.session_state["last_base_val"] = data.get("base_value")
                    st.session_state["tx_history"].append(
                        {
                            "Amount": f"${amount:.2f}",
                            "ProductCD": product_cd,
                            "Email": p_email,
                            "Risk": risk,
                            "Probability": f"{prob:.1%}",
                            "Flagged": "🚨 Yes" if flagged else "✅ No",
                        }
                    )
                elif res.status_code == 401:
                    st.error("🔑 **Authentication required.** Set `FRAUD_API_KEY` env var.")
                else:
                    st.error(f"API Error ({res.status_code}): {res.text}")
            except Exception as exc:
                st.error(f"Connection Failed at `{API_URL}`: {exc}")

    with col2:
        st.subheader("TreeSHAP Attribution (Log-Odds)")
        if st.session_state.get("last_shap"):
            shap_data = st.session_state["last_shap"]
            top_items = list(shap_data.items())[:15][::-1]
            features = [k for k, _ in top_items]
            scores = [v for _, v in top_items]
            colors = ["#d9534f" if v > 0 else "#5cb85c" for v in scores]

            base_note = (
                f" (base log-odds: {st.session_state['last_base_val']})"
                if st.session_state.get("last_base_val") is not None
                else ""
            )
            fig_bar = go.Figure(
                go.Bar(x=scores, y=features, orientation="h", marker_color=colors)
            )
            fig_bar.update_layout(
                title=f"Top 15 Feature Drivers{base_note}",
                xaxis_title="TreeSHAP Contribution (Log-Odds; + increases fraud risk)",
                height=440,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("Click **Evaluate Transaction** to view TreeSHAP feature drivers.")

    st.markdown("---")
    st.subheader("📋 Transaction History (this session)")
    if st.session_state["tx_history"]:
        st.dataframe(pd.DataFrame(st.session_state["tx_history"]), use_container_width=True, hide_index=True)
        if st.button("Clear History"):
            st.session_state["tx_history"] = []
            st.rerun()
    else:
        st.info("No transactions evaluated yet.")

with tab_batch:
    st.subheader("Upload Transactions CSV (up to 1,000 rows)")
    uploaded = st.file_uploader("Choose a CSV file containing IEEE-CIS raw columns", type=["csv"])
    explain_batch = st.checkbox("Include SHAP attributions in batch response (slower)", value=False)

    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        missing_req = [c for c in REQUIRED_BATCH_COLS if c not in batch_df.columns]
        if missing_req:
            st.error(f"Missing required columns: {missing_req}")
        else:
            if len(batch_df) > 1000:
                st.warning(f"CSV has {len(batch_df)} rows; slicing first 1,000 rows for `/predict/batch`.")
                batch_df = batch_df.head(1000)

            st.write(f"Loaded **{len(batch_df)}** transactions.")
            if st.button("Run Batch Scoring", type="primary"):
                records = dataframe_to_records(batch_df)
                try:
                    res = requests.post(
                        f"{API_URL}/predict/batch",
                        json={"transactions": records, "explain": explain_batch},
                        headers=_auth_headers(),
                        timeout=60,
                    )
                    if res.status_code == 200:
                        out = res.json()
                        b1, b2, b3 = st.columns(3)
                        b1.metric("Scored", out["total"])
                        b2.metric("Flagged", out["flagged"])
                        b3.metric("Flag Rate", f"{out['flagged'] / max(out['total'], 1):.1%}")

                        scored_df = pd.concat(
                            [batch_df.reset_index(drop=True), pd.DataFrame(out["results"])],
                            axis=1,
                        )
                        st.dataframe(scored_df.head(100), use_container_width=True, hide_index=True)
                        st.download_button(
                            "Download Scored CSV",
                            scored_df.to_csv(index=False).encode("utf-8"),
                            file_name="scored_transactions.csv",
                            mime="text/csv",
                        )
                    else:
                        st.error(f"Batch API Error ({res.status_code}): {res.text}")
                except Exception as exc:
                    st.error(f"Batch Request Failed: {exc}")
