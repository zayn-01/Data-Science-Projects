import sys
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.metrics import compute_decile_table, compute_uplift_metrics
from src.history_segments import history_segment_for_value
from src.model_compat import econml_lightgbm_array_compat
from src.model_bundle import MODEL_BUNDLE_VERSION
from src.preprocessing import encode_features

st.set_page_config(page_title="Campaign Uplift Engine", layout="wide")
st.title("Campaign Uplift & Incremental Targeting Dashboard")
st.caption("Hillstrom randomized email test | Per-campaign uplift evaluation")


@st.cache_data
def load_data():
    try:
        preds = pd.read_csv(PROJECT_ROOT / "artifacts" / "test_predictions.csv")
        bundle = joblib.load(PROJECT_ROOT / "artifacts" / "uplift_bundle.joblib")
    except FileNotFoundError:
        return None, None
    if bundle.get("bundle_version") != MODEL_BUNDLE_VERSION:
        return None, None
    return preds, bundle


preds, bundle = load_data()
if preds is None or bundle is None:
    st.error("Model artifacts are missing. Run `python src/train.py` from the project directory.")
    st.stop()

# Sidebar Controls
st.sidebar.header("Campaign Targeting Simulator")
arm_labels = {
    "mens_email": "Men's E-Mail",
    "womens_email": "Women's E-Mail",
}
campaign_arm = st.sidebar.selectbox(
    "Campaign arm vs. no email",
    list(arm_labels),
    format_func=lambda arm: arm_labels[arm],
)
model_options = {
    "S-Learner": "s_learner",
    "T-Learner": "t_learner",
    "X-Learner": "x_learner",
}
SCORE_COLUMNS = {
    "s_learner": "s_uplift",
    "t_learner": "t_uplift",
    "x_learner": "x_uplift",
}
default_model_index = 0 if campaign_arm == "mens_email" else 1
model_choice = st.sidebar.radio(
    "Meta-Learner Model",
    list(model_options),
    index=default_model_index,
    key=f"model_choice_{campaign_arm}",
)
model_key = model_options[model_choice]
arm_preds = preds.loc[preds["campaign_arm"] == campaign_arm].copy()
t_test = arm_preds["t_binary"].to_numpy()
scores = arm_preds[SCORE_COLUMNS[model_key]].to_numpy()
target_pct = st.sidebar.slider("Target Top % of Customers", min_value=5, max_value=100, value=30, step=5)
email_cost = st.sidebar.number_input("Cost per Email ($)", min_value=0.0, max_value=5.0, value=0.10, step=0.05)
visit_value = st.sidebar.number_input("Avg Gross Margin per Visit ($)", min_value=1.0, max_value=100.0, value=8.50, step=0.50)

metrics = compute_uplift_metrics(arm_preds["visit"].to_numpy(), scores, t_test)
deciles = compute_decile_table(arm_preds["visit"].to_numpy(), scores, t_test)
summary = pd.DataFrame(bundle["evaluation_summary"])
model_summary = summary.loc[
    (summary["campaign_arm"] == campaign_arm) & (summary["model"] == model_key)
].iloc[0]
holdout_summary = pd.DataFrame(bundle["holdout_evaluation"])
holdout_row = holdout_summary.loc[
    (holdout_summary["campaign_arm"] == campaign_arm)
    & (holdout_summary["model"] == model_key)
].iloc[0]

# ROI Simulation at Chosen Target %
k = max(1, math.ceil((target_pct / 100.0) * len(arm_preds)))
target_fraction = round(target_pct / 100.0, 2)
policy_interval = next(
    interval
    for interval in holdout_row["policy_intervals"]
    if interval["target_fraction"] == target_fraction
)
inc_visits_targeted = metrics["qini_curve"][k]
inc_visits_blanket = metrics["qini_curve"][-1]
net_profit_targeted = inc_visits_targeted * visit_value - k * email_cost
net_profit_blanket = inc_visits_blanket * visit_value - len(arm_preds) * email_cost
net_profit_ci_low = (
    policy_interval["incremental_visits_ci_low"] * visit_value - k * email_cost
)
net_profit_ci_high = (
    policy_interval["incremental_visits_ci_high"] * visit_value - k * email_cost
)
targeting_gain = float(
    metrics["qini_curve"][k] - metrics["random_qini"][k]
)
targeting_gain_ci_low = policy_interval["incremental_visits_vs_random_ci_low"]
targeting_gain_ci_high = policy_interval["incremental_visits_vs_random_ci_high"]
share_of_lift = (
    f"{inc_visits_targeted / inc_visits_blanket:.1%} of estimated lift"
    if inc_visits_blanket > 0
    else "No positive estimated blanket lift"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Qini AUC (scaled)", f"{metrics['qini_auc']:.5f}")
c2.metric(f"Incremental Visits (Top {target_pct}%)", f"{inc_visits_targeted:,.0f}", share_of_lift)
c3.metric("Simulated Net Profit", f"${net_profit_targeted:,.2f}", f"${net_profit_targeted - net_profit_blanket:+,.2f} vs. blanket send")
c4.metric("Observed Uplift @ Top 30%", f"{metrics['uplift_at_30'] * 100:+.2f} pp")
st.caption(
    "ROI is an illustrative scenario based on randomized holdout estimates and the "
    "entered cost/value assumptions; it is not a guaranteed profit forecast."
)
st.caption(
    f"Top-{target_pct}% estimated net-value 95% profile-bootstrap interval: "
    f"${net_profit_ci_low:,.2f} to ${net_profit_ci_high:,.2f}."
)
st.caption(
    f"Top-{target_pct}% ranked targeting vs random at the same send volume: "
    f"{targeting_gain:+,.1f} incremental visits "
    f"(95% profile-bootstrap interval "
    f"{targeting_gain_ci_low:+,.1f} to {targeting_gain_ci_high:+,.1f})."
)
st.caption(
    f"Development-only grouped CV ({bundle['development_cv_folds']} folds): "
    f"Qini AUC {model_summary['qini_auc_mean']:.5f} ± "
    f"{model_summary['qini_auc_std']:.5f}; 30% uplift "
    f"{model_summary['uplift_at_30_mean'] * 100:+.2f} ± "
    f"{model_summary['uplift_at_30_std'] * 100:.2f} pp."
)
st.caption(
    "Untouched profile-grouped holdout, 95% group-bootstrap intervals: "
    f"Qini AUC [{holdout_row['qini_auc_ci_low']:.5f}, "
    f"{holdout_row['qini_auc_ci_high']:.5f}], "
    f"30% uplift [{holdout_row['uplift_at_30_ci_low'] * 100:+.2f}, "
    f"{holdout_row['uplift_at_30_ci_high'] * 100:+.2f}] pp."
)

# Charts Row
col_left, col_right = st.columns(2)

with col_left:
    pct_axis = np.linspace(0, 100, len(metrics["qini_curve"]))
    fig_qini = go.Figure()
    fig_qini.add_trace(go.Scatter(x=pct_axis, y=metrics["qini_curve"], name=f"{model_choice} — {arm_labels[campaign_arm]}", line=dict(width=3)))
    fig_qini.add_trace(go.Scatter(x=pct_axis, y=metrics["random_qini"], name="Random Targeting", line=dict(dash="dot", color="gray")))
    fig_qini.add_vline(x=target_pct, line_dash="dash", line_color="green", annotation_text=f"Cutoff: {target_pct}%")
    fig_qini.update_layout(title="Qini Curve (Cumulative Incremental Visits)", xaxis_title="% Customers Targeted", yaxis_title="Incremental Visits")
    st.plotly_chart(fig_qini, width="stretch")

with col_right:
    fig_dec = px.bar(
        deciles,
        x="decile",
        y="actual_uplift",
        title="Observed Visit Uplift by Predicted Decile (D1 = Highest)",
        labels={"decile": "Predicted Uplift Decile", "actual_uplift": "Observed Lift"},
        color="actual_uplift",
        color_continuous_scale="Blues",
    )
    fig_dec.update_yaxes(tickformat=".1%")
    st.plotly_chart(fig_dec, width="stretch")

# Live Single-Customer Scorer
st.subheader("Live Customer CATE Scorer")
with st.form("live_scorer"):
    fc1, fc2, fc3, fc4 = st.columns(4)
    recency = fc1.slider("Recency (Months)", 1, 12, 3)
    history = fc2.number_input("12-Mo Spend ($)", 30.0, 3500.0, 320.0)
    hist_seg = history_segment_for_value(history)
    fc3.text_input("History Segment (derived)", value=hist_seg, disabled=True)
    channel = fc4.selectbox("Channel", ["Web", "Phone", "Multichannel"])

    fc5, fc6, fc7, fc8 = st.columns(4)
    zip_code = fc5.selectbox("Zip Tier", ["Urban", "Surburban", "Rural"])
    mens = fc6.selectbox("Bought Mens (0/1)", [1, 0])
    womens = fc7.selectbox("Bought Womens (0/1)", [0, 1])
    newbie = fc8.selectbox("Newbie (0/1)", [0, 1])

    submitted = st.form_submit_button("Estimate Individual Uplift")

if submitted:
    row = pd.DataFrame([{
        "recency": recency,
        "history_segment": hist_seg,
        "history": history,
        "mens": mens,
        "womens": womens,
        "zip_code": zip_code,
        "newbie": newbie,
        "channel": channel,
    }])
    encoded, _, _ = encode_features(
        row,
        feature_columns=bundle["feature_columns"],
        column_mapping=bundle["column_mapping"],
    )
    arm_model = bundle["models"][campaign_arm][model_key]
    if model_key == "x_learner":
        with econml_lightgbm_array_compat():
            pred = float(arm_model.effect(encoded)[0])
    elif model_key == "s_learner":
        pred = float(
            arm_model.predict_proba(encoded.assign(treatment=1))[:, 1][0]
            - arm_model.predict_proba(encoded.assign(treatment=0))[:, 1][0]
        )
    else:
        pred = float(
            arm_model["m1"].predict_proba(encoded)[:, 1][0]
            - arm_model["m0"].predict_proba(encoded)[:, 1][0]
        )
    st.success(
        f"Estimated {arm_labels[campaign_arm]} effect ({model_choice}): "
        f"**{pred * 100:+.2f} percentage points** incremental visit probability."
    )
    st.caption(
        "Point estimate only: individual treatment-effect uncertainty is not "
        "estimated. Validate any targeting policy in a prospective randomized campaign."
    )