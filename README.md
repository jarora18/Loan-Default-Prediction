# 🏦 Loan Default Prediction & Explainable AI (XAI) Dashboard

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-green)
![SHAP](https://img.shields.io/badge/XAI-SHAP-purple)

An end-to-end **Credit Risk Scoring & Explainable AI (XAI)** web application built with **Python, XGBoost, Random Forest, Logistic Regression, SHAP, and Streamlit**. The dashboard predicts borrower default probability in real time and explains *why* a model assigned a low, medium, or high risk score using game-theoretic SHAP waterfall plots.

*(Update the Streamlit badge URL above with your live `https://<your-app-name>.streamlit.app` link after deploying.)*

---

## ✨ Key Features

- **Multi-Model Benchmarking:** Compare predictions and validation metrics across **XGBoost**, **Random Forest**, and **Logistic Regression** directly from the sidebar.
- **Domain Feature Engineering:** Automatically computes 7 financial risk ratios (`loan_to_income`, `est_annual_payment`, `payment_to_income`, `risk_delinquency_idx`, `dti_x_rate`, `total_debt_burden`, and `credit_utilization_proxy`) via a custom Scikit-Learn transformer (`CreditFeatureEngineer`).
- **Real-Time SHAP Explainability:** Generates local **SHAP Waterfall** plots (`TreeExplainer` for tree ensembles and `LinearExplainer` for Logistic Regression) highlighting which features push default risk up or down.
- **Interactive Credit Risk Dashboard:** Dark-themed UI featuring portfolio KPI cards, a radial default probability gauge, model ROC-AUC comparisons, and credit score default distributions.

---

## 📊 Model Performance

Evaluated on a stratified 20% holdout test set (4,000 borrower profiles out of 20,000 records):

| Model | Accuracy | ROC-AUC | Role |
| :--- | :---: | :---: | :--- |
| **XGBoost** | **~96.92%** | **~0.9952** | Primary non-linear classifier |
| **Random Forest** | ~96.73% | ~0.9931 | Bagging ensemble baseline |
| **Logistic Regression** | ~97.28% | ~0.996 | Regularized linear baseline |

---

## 🗂️ Project Structure

```text
loan-default-xai/
├── .streamlit/
│   └── config.toml          # Custom dark theme configuration
├── app.py                   # Streamlit dashboard & SHAP visualization UI
├── train_model.py           # Data generation, feature engineering & model training
├── model_artifacts.pkl      # Serialized models, scaler, transformer & metrics
├── credit_data.csv          # Generated borrower credit dataset
├── requirements.txt         # Python dependencies
├── .gitignore               # Excludes virtual environments & cache files
└── README.md                # Project documentation
