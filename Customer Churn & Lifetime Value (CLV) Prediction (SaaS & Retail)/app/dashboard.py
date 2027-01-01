import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))) 

import streamlit as st
import plotly.express as px
from src.campaign import plan_campaign
from src.predictions import load_predictions
from src.segments import assign_segments

st.set_page_config(page_title="Churn & CLV Intelligence Cockpit", layout="wide")

st.title("📊 Customer Churn & Lifetime Value (CLV) Analytics")
st.markdown("Predictive dashboard powered by BG/NBD & Gamma-Gamma Models on Real E-Commerce Data.")

# Data Initialization with Real Dataset
@st.cache_data
def load_and_fit_data():
    return load_predictions()

all_preds = load_and_fit_data()
use_seasonal = st.toggle(
    "Apply seasonal correction (experimental)",
    help=(
        "Scales forecasts by how far off the model was in the same 90 days "
        "last year. Based on one earlier year, so treat it as a scenario."
    )
)
df_preds = all_preds[all_preds['seasonally_adjusted'] == use_seasonal].copy()
df_preds['segment'] = assign_segments(df_preds)
st.caption(
    f"Predictions for the 90 days after {df_preds['observation_date'].iloc[0]}. "
    f"Seasonal factor: {df_preds['seasonal_factor'].iloc[0]:.2f}"
)

# KPI Metrics Header
col1, col2, col3, col4 = st.columns(4)
col1.metric("Customers Scored", f"{len(df_preds):,}")
col2.metric(
    "Avg. 90-Day No-Purchase Risk",
    f"{df_preds['p_no_purchase'].mean()*100:.1f}%"
)
col3.metric("Avg Predicted 90D CLV", f"£{df_preds['predicted_clv'].mean():,.2f}")
col4.metric(
    "High No-Purchase Risk (>75%)",
    f"{(df_preds['p_no_purchase'] > 0.75).sum()}"
)

st.divider()

# Layout: Segmentation & Individual Risk Lookup
left_col, right_col = st.columns([2, 1])

with left_col:
    st.subheader("Customer Value vs. Churn Risk Matrix")
    fig = px.scatter(
        df_preds,
        x="p_no_purchase",
        y="predicted_clv",
        size=df_preds["frequency"] + 1,
        color="p_no_purchase",
        color_continuous_scale="Bluered",
        log_y=True,
        range_y=[1, 100000],
        height=550,
        labels={
            "p_no_purchase": "Probability of No Purchase in 90 Days",
            "predicted_clv": "Predicted 90D CLV (£, log scale)"
        },
        hover_data=["customer_id", "frequency", "monetary_value"]
    )
    st.plotly_chart(fig, width='stretch')

with right_col:
    st.subheader("🔍 Individual Account Lookup")
    selected_id = st.selectbox("Select Customer ID", df_preds['customer_id'].unique())
    cust_data = df_preds[df_preds['customer_id'] == selected_id].iloc[0]
    
    st.write(f"**Customer ID:** {int(selected_id)}")
    if cust_data['frequency'] == 0:
        status = "⚪ Cannot be estimated from one purchase"
    elif cust_data['p_active'] > 0.5:
        status = "🟢 More likely active"
    else:
        status = "🔴 More likely inactive"
    st.write(f"**Estimated BG/NBD status:** {status}")
    st.progress(
        float(cust_data['p_no_purchase']),
        text=(
            "Probability of no purchase in next 90 days: "
            f"{cust_data['p_no_purchase']*100:.1f}%"
        )
    )
    st.write(f"**Historical Frequency:** {int(cust_data['frequency'])} repeat purchases")
    st.write(f"**Days Since Last Purchase:** {cust_data['days_since_last_purchase']:.0f}")
    st.caption("Purchase-history signal (not a causal explanation):")
    st.info(cust_data['risk_reason'])
    st.write(f"**Predicted 90-Day Spend:** £{cust_data['predicted_clv']:.2f}")

    # Actionable Recommendation Engine Logic
    st.markdown("---")
    st.markdown("**💡 Prescriptive Action:**")
    if cust_data['segment'] == 'vip_high_risk':
        st.error("🚨 VIP High Risk: Test a targeted retention offer against a no-offer control.")
    elif cust_data['segment'] == 'high_risk':
        st.warning("⚠️ High Risk: Test a low-cost re-engagement message and measure incremental lift.")
    else:
        st.success("✅ Lower Risk: Continue relevant loyalty messaging and monitor repeat purchases.")

# Campaign planner
st.divider()
st.subheader("🎯 Campaign Planner")
st.caption(
    "The success rate is your assumption: this dataset has no past campaigns to "
    "learn it from. Profit is an estimate for planning, not a forecast."
)
if 'expected_order_value' not in df_preds.columns:
    st.warning("Saved predictions are out of date. Run: python -m src.predictions")
else:
    inputs = st.columns(5)
    budget = inputs[0].number_input("Budget (£)", min_value=1.0, value=1000.0, step=100.0)
    contact_cost = inputs[1].number_input("Cost per contact (£)", min_value=0.01, value=1.0)
    offer_value = inputs[2].number_input("Offer value (£)", min_value=0.0, value=5.0)
    margin = inputs[3].number_input("Profit margin (%)", 1.0, 100.0, 30.0) / 100
    success_rate = inputs[4].number_input("Assumed success rate (%)", 0.0, 100.0, 5.0) / 100
    include_one_time = st.checkbox(
        "Include one-time buyers",
        help="The model cannot tell which one-time buyers have already left, so this is optimistic."
    )
    targets, plan = plan_campaign(
        df_preds, budget, contact_cost, offer_value, margin, success_rate,
        include_one_time_buyers=include_one_time
    )
    if targets.empty:
        st.info("No customer is profitable to contact under these assumptions.")
    else:
        results = st.columns(4)
        results[0].metric("Customers to Contact", f"{plan['customers']:,}")
        results[1].metric("Expected Cost", f"£{plan['expected_cost']:,.0f}")
        results[2].metric("Expected Extra Profit", f"£{plan['expected_profit']:,.0f}")
        results[3].metric("Break-even Success Rate", f"{plan['break_even_success_rate']:.1%}")

        needed = plan['test_customers_per_group']
        if needed is not None and 2 * needed > plan['customers']:
            st.warning(
                f"To measure this effect reliably, an A/B test needs about {needed:,} "
                f"customers per group, but the plan has only {plan['customers']:,} in "
                "total. Test a larger group before trusting the assumed success rate."
            )
        elif needed is not None:
            st.success(f"An A/B test needs about {needed:,} customers per group.")

        columns = [
            'customer_id', 'p_no_purchase', 'expected_order_value',
            'expected_cost', 'expected_profit'
        ]
        st.dataframe(targets[columns].round(2), hide_index=True)
        st.download_button(
            "Download target list (CSV)",
            targets[columns].to_csv(index=False),
            file_name="campaign_targets.csv"
        )
