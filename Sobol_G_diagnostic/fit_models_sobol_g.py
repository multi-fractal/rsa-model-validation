"""
fit_models_sobol_g.py

Sobol' G-function Diagnostic Triad setup:
1. rf_standard (Reference Benchmark)
2. xgb_diagnostic (High global R² ~0.95+, but hidden structural RSA drop)
3. xgb_tuned (Full structural rehabilitation via hyperparameter tuning)
"""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score

# ==========================================================
# Load datasets
# ==========================================================

df_train = pd.read_csv("sobol_g_train.csv")
df_test = pd.read_csv("sobol_g_test.csv")

X_train = df_train.iloc[:, :-1].values
Y_train = df_train.iloc[:, -1].values

X_test = df_test.iloc[:, :-1].values
Y_test = df_test.iloc[:, -1].values


# ==========================================================
# Models (The Sobol' Diagnostic Triad)
# ==========================================================

models = {

    # 1. Эталонный Random Forest
    "rf_standard": RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    ),

    # 2. Диагностический XGBoost (Высокий глобальный R² ~0.95+, но скрытый структурный дефект RSA)
    "xgb_diagnostic": XGBRegressor(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.1,
        random_state=42
    ),

    # 3. Тюнингованный XGBoost (Полная структурная реабилитация через сложную глубину и шаг)
    "xgb_tuned": XGBRegressor(
        n_estimators=600,
        max_depth=8,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42
    )
}


# ==========================================================
# Train models and save predictions
# ==========================================================

for name, model in models.items():

    print("=" * 60)
    print(f"Training {name}")

    model.fit(X_train, Y_train)

    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)

    r2_train = r2_score(Y_train, pred_train)
    r2_test = r2_score(Y_test, pred_test)

    print(f"Train R² = {r2_train:.6f}")
    print(f" Test R² = {r2_test:.6f}")

    # Save train predictions
    out_train = df_train.copy()
    out_train.iloc[:, -1] = pred_train
    filename_train = f"sobol_{name}_train_generated.csv"
    out_train.to_csv(filename_train, index=False)

    # Save test predictions
    out_test = df_test.copy()
    out_test.iloc[:, -1] = pred_test
    filename_test = f"sobol_{name}_test_generated.csv"
    out_test.to_csv(filename_test, index=False)

    print(f"Saved: {filename_train}")
    print(f"Saved: {filename_test}")