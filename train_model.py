import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        df["loan_to_income"] = df["loan_amount"] / (df["annual_income"] + 1)
        df["est_annual_payment"] = (
            df["loan_amount"] * (df["interest_rate"] / 100.0)
        ) / (1 - (1 + df["interest_rate"] / 100.0) ** -3)
        df["payment_to_income"] = df["est_annual_payment"] / (
            df["annual_income"] + 1
        )
        df["risk_delinquency_idx"] = df["late_payments_2yr"] * (
            850 - df["credit_score"]
        )
        df["dti_x_rate"] = df["debt_to_income"] * df["interest_rate"]
        df["total_debt_burden"] = (
            df["debt_to_income"] + df["payment_to_income"]
        )
        df["credit_utilization_proxy"] = df["loan_amount"] / (
            df["credit_score"] * 100
        )
        return df


def generate_credit_data(n_samples=20000):
    np.random.seed(42)
    data = pd.DataFrame({
        "age": np.random.randint(21, 70, n_samples),
        "annual_income": np.random.normal(65000, 25000, n_samples).clip(
            18000, 250000
        ),
        "loan_amount": np.random.normal(18000, 9000, n_samples).clip(
            2000, 60000
        ),
        "interest_rate": np.random.uniform(5.5, 24.0, n_samples),
        "debt_to_income": np.random.uniform(0.05, 0.65, n_samples),
        "credit_score": np.random.normal(670, 75, n_samples).clip(300, 850),
        "credit_history_years": np.random.randint(1, 30, n_samples),
        "late_payments_2yr": np.random.poisson(0.8, n_samples),
    })

    loan_to_income = data["loan_amount"] / data["annual_income"]
    est_payment = (data["loan_amount"] * (data["interest_rate"] / 100.0)) / (
        1 - (1 + data["interest_rate"] / 100.0) ** -3
    )
    payment_to_income = est_payment / data["annual_income"]

    # Realistic non-linear underwriting rules + controlled stochastic noise
    risk_score = (
        -6.5
        + (data["debt_to_income"] * 11.5)
        + (data["interest_rate"] * 0.28)
        + (data["late_payments_2yr"] ** 1.4) * 2.1
        - ((data["credit_score"] - 640) * 0.042)
        + (loan_to_income * 7.5)
        + (payment_to_income * 9.0)
        + np.where(
            (data["credit_score"] < 610) & (data["debt_to_income"] > 0.38),
            3.5,
            0.0,
        )
        + np.where(
            (data["late_payments_2yr"] >= 2) & (loan_to_income > 0.35),
            3.0,
            0.0,
        )
        - np.where(
            (data["credit_score"] > 740) & (data["debt_to_income"] < 0.25),
            2.5,
            0.0,
        )
        - (data["credit_history_years"] * 0.05)
        + np.random.normal(0, 0.65, n_samples)  # Realistic borrower variance
    )

    prob = 1 / (1 + np.exp(-risk_score))
    data["default"] = (prob >= 0.5).astype(int)
    return data


def main():
    df = generate_credit_data()
    df.to_csv("credit_data.csv", index=False)

    X = df.drop("default", axis=1)
    y = df["default"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    fe = CreditFeatureEngineer()
    X_train_fe = fe.fit_transform(X_train)
    X_test_fe = fe.transform(X_test)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_fe)
    X_test_scaled = scaler.transform(X_test_fe)

    models = {
        "Logistic Regression": LogisticRegression(C=2.0, max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=16,
            min_samples_split=4,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=500,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    results = {}
    trained_models = {}

    for name, model in models.items():
        if name == "Logistic Regression":
            model.fit(X_train_scaled, y_train)
            preds = model.predict(X_test_scaled)
            probs = model.predict_proba(X_test_scaled)[:, 1]
        else:
            model.fit(X_train_fe, y_train)
            preds = model.predict(X_test_fe)
            probs = model.predict_proba(X_test_fe)[:, 1]

        results[name] = {
            "Accuracy": round(accuracy_score(y_test, preds) * 100, 2),
            "ROC-AUC": round(roc_auc_score(y_test, probs), 4),
        }
        trained_models[name] = model

    joblib.dump(
        {
            "models": trained_models,
            "scaler": scaler,
            "feature_engineer": fe,
            "metrics": results,
            "features": list(X_train_fe.columns),
            "raw_features": list(X.columns),
        },
        "model_artifacts.pkl",
    )

    print("Training complete! High-Accuracy Model Metrics:")
    for k, v in results.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()