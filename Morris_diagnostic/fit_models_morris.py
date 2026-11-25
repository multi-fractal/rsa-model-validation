"""
fit_models_morris.py

Morris function Diagnostic Triad setup:
1. rf_standard (Reference Baseline)
2. xgb_diagnostic (High global R², but hidden structural RSA degradation due to limited depth)
3. xgb_tuned (Full structural rehabilitation via deep trees and refined learning rate)
"""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score

# ==========================================================
# Load datasets
# ==========================================================

df_train = pd.read_csv("morris_train.csv")
df_test = pd.read_csv("morris_test.csv")

X_train = df_train.iloc[:, :-1].values
Y_train = df_train.iloc[:, -1].values

X_test = df_test.iloc[:, :-1].values
Y_test = df_test.iloc[:, -1].values

# ==========================================================
# Models (The Morris Diagnostic Triad)
# ==========================================================

models = {

    # 1. Эталонный Random Forest (базовый ансамбль)
    "rf_standard": RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    ),

    # 2. Диагностический XGBoost (высокий global R², но поверхностная глубина max_depth=3 
    # не справляется со сложными взаимодействиями 3-го и 4-го порядков, проваливая RSA)
    "xgb_diagnostic": XGBRegressor(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.1,
        random_state=42
    ),

    # 3. Тюнингованный XGBoost (глубокие деревья max_depth=8, шаг и регуляризация 
    # для полной структурной реабилитации взаимодействий Морриса)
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
    filename_train = f"morris_{name}_train_generated.csv"
    out_train.to_csv(filename_train, index=False)

    # Save test predictions
    out_test = df_test.copy()
    out_test.iloc[:, -1] = pred_test
    filename_test = f"morris_{name}_test_generated.csv"
    out_test.to_csv(filename_test, index=False)

    print(f"Saved: {filename_train}")
    print(f"Saved: {filename_test}")