import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from train_model import (  # Required so joblib can deserialize the saved transformer
    CreditFeatureEngineer,
)

st.set_page_config(
    page_title="Credit Risk & Explainable AI Dashboard",
    page_icon="🏦",
    layout="wide",
)

# Custom CSS for KPI cards
st.markdown(
    """
<style>
    .metric-card {
        background-color: #161b26;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #262d3d;
    }
    .metric-title { font-size: 14px; color: #9ca3af; }
    .metric-value { font-size: 28px; font-weight: 700; color: #ffffff; margin-top: 5px; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_assets():
    artifacts = joblib.load("model_artifacts.pkl")
    df = pd.read_csv("credit_data.csv")
    return artifacts, df


artifacts, df = load_assets()
models = artifacts["models"]
scaler = artifacts["scaler"]
fe = artifacts["feature_engineer"]
metrics = artifacts["metrics"]
features = artifacts["features"]
raw_features = artifacts["raw_features"]

# --- SIDEBAR: CUSTOMER INPUTS ---
st.sidebar.header("👤 Borrower Financial Profile")
model_choice = st.sidebar.selectbox(
    "Select ML Model", ["XGBoost", "Random Forest", "Logistic Regression"]
)

st.sidebar.markdown("---")
age = st.sidebar.slider("Age", 21, 70, 34)
annual_income = st.sidebar.number_input(
    "Annual Income ($)", 18000, 250000, 52000, step=2000
)
loan_amount = st.sidebar.number_input(
    "Requested Loan Amount ($)", 2000, 60000, 22000, step=1000
)
interest_rate = st.sidebar.slider("Interest Rate (%)", 5.5, 24.0, 14.5, step=0.5)
debt_to_income = st.sidebar.slider(
    "Debt-to-Income Ratio (DTI)", 0.05, 0.65, 0.38, step=0.01
)
credit_score = st.sidebar.slider("Credit Score", 300, 850, 615)
credit_history_years = st.sidebar.slider("Credit History (Years)", 1, 30, 6)
late_payments_2yr = st.sidebar.slider("Late Payments (Last 2 Yrs)", 0, 8, 2)

input_df = pd.DataFrame([{
    "age": age,
    "annual_income": annual_income,
    "loan_amount": loan_amount,
    "interest_rate": interest_rate,
    "debt_to_income": debt_to_income,
    "credit_score": credit_score,
    "credit_history_years": credit_history_years,
    "late_payments_2yr": late_payments_2yr,
}])

# --- ENGINEER FEATURES & PREDICT ---
input_fe = fe.transform(input_df)
selected_model = models[model_choice]

if model_choice == "Logistic Regression":
    input_processed = scaler.transform(input_fe)
    default_prob = selected_model.predict_proba(input_processed)[0][1]
else:
    default_prob = selected_model.predict_proba(input_fe)[0][1]

if default_prob < 0.30:
    risk_category = "LOW RISK"
    risk_color = "#10b981"
elif default_prob < 0.60:
    risk_category = "MEDIUM RISK"
    risk_color = "#f59e0b"
else:
    risk_category = "HIGH RISK"
    risk_color = "#ef4444"

# --- HEADER & TOP PORTFOLIO KPI CARDS ---
st.title("🏦 Borrower Risk Overview & Explainable AI")
st.caption(
    "Real-time credit default scoring powered by Machine Learning & SHAP"
    " interpretability"
)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.markdown(
        f"""<div class="metric-card">
        <div class="metric-title">Portfolio Exposure</div>
        <div class="metric-value">${df['loan_amount'].sum()/1e6:.2f}M</div>
    </div>""",
        unsafe_allow_html=True,
    )
with kpi2:
    st.markdown(
        f"""<div class="metric-card">
        <div class="metric-title">Active Borrowers</div>
        <div class="metric-value">{len(df):,}</div>
    </div>""",
        unsafe_allow_html=True,
    )
with kpi3:
    st.markdown(
        f"""<div class="metric-card">
        <div class="metric-title">{model_choice} ROC-AUC</div>
        <div class="metric-value">{metrics[model_choice]['ROC-AUC']}</div>
    </div>""",
        unsafe_allow_html=True,
    )
with kpi4:
    st.markdown(
        f"""<div class="metric-card">
        <div class="metric-title">Applicant Risk Status</div>
        <div class="metric-value" style="color:{risk_color};">{risk_category} ({default_prob*100:.1f}%)</div>
    </div>""",
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# --- ROW 2: APPLICANT RISK GAUGE & SHAP EXPLANATION ---
col_left, col_right = st.columns([1, 1.4])

with col_left:
    st.subheader("🎯 Default Probability Gauge")
    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=default_prob * 100,
            number={"suffix": "%", "font": {"size": 42}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": risk_color},
                "bgcolor": "#161b26",
                "steps": [
                    {"range": [0, 30], "color": "rgba(16, 185, 129, 0.2)"},
                    {"range": [30, 60], "color": "rgba(245, 158, 11, 0.2)"},
                    {"range": [60, 100], "color": "rgba(239, 68, 68, 0.2)"},
                ],
            },
        )
    )
    fig_gauge.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "white"},
        height=320,
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig_gauge, use_container_width=True)

with col_right:
    st.subheader("🔍 SHAP Explainability: Why did the model predict this?")
    if model_choice in ["XGBoost", "Random Forest"]:
        explainer = shap.TreeExplainer(selected_model)
        shap_values = explainer.shap_values(input_fe)
        if isinstance(shap_values, list):
            sv = shap_values[1][0]
            base_val = explainer.expected_value[1]
        elif len(shap_values.shape) == 3:
            sv = shap_values[0, :, 1]
            base_val = explainer.expected_value[1]
        else:
            sv = shap_values[0]
            base_val = explainer.expected_value
    else:
        background = scaler.transform(
            fe.transform(df[raw_features]).sample(200, random_state=42)
        )
        explainer = shap.LinearExplainer(selected_model, background)
        sv = explainer.shap_values(input_processed)[0]
        base_val = explainer.expected_value

    explanation = shap.Explanation(
        values=sv,
        base_values=base_val,
        data=input_fe.iloc[0].values,
        feature_names=features,
    )

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor("#161b26")
    ax.set_facecolor("#161b26")
    shap.plots.waterfall(explanation, show=False)
    st.pyplot(fig, use_container_width=True)

# --- ROW 3: PORTFOLIO ANALYTICS & MODEL BENCHMARKING ---
st.markdown("---")
b1, b2 = st.columns(2)

with b1:
    st.subheader("📊 Model Performance Comparison")
    metrics_df = pd.DataFrame(metrics).T.reset_index()
    metrics_df.columns = ["Model", "Accuracy (%)", "ROC-AUC"]
    fig_bar = px.bar(
        metrics_df,
        x="ROC-AUC",
        y="Model",
        orientation="h",
        color="Model",
        color_discrete_sequence=["#7c4dff", "#9b72ff", "#5e35b1"],
        text="ROC-AUC",
    )
    fig_bar.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        height=280,
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with b2:
    st.subheader("📈 Portfolio Risk Distribution by Credit Score")
    fig_hist = px.histogram(
        df,
        x="credit_score",
        color="default",
        barmode="overlay",
        color_discrete_map={0: "#7c4dff", 1: "#ef4444"},
        labels={"default": "Defaulted (1=Yes)"},
    )
    fig_hist.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=280,
    )
    st.plotly_chart(fig_hist, use_container_width=True)