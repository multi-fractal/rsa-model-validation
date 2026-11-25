"""
fit_models_ishigami.py

Final setup: RF Standard (Benchmark) vs SVR Diagnostic (High R² ~0.94, 
hidden structural flaw) vs SVR Tuned (Full structural recovery).
"""

import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score


# ==========================================================
# Load datasets
# ==========================================================

df_train = pd.read_csv("ishigami_train.csv")
df_test = pd.read_csv("ishigami_test.csv")

X_train = df_train.iloc[:, :-1].values
Y_train = df_train.iloc[:, -1].values

X_test = df_test.iloc[:, :-1].values
Y_test = df_test.iloc[:, -1].values


# ==========================================================
# Models (The Diagnostic Triad)
# ==========================================================

models = {

    # 1. Эталонный Random Forest
    "rf_standard": RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    ),

    # 2. Диагностический SVR (Высокий R² ~0.94, но скрытая структурная патология)
    "svr_diagnostic": SVR(
        kernel='rbf',
        C=10.0,
        epsilon=0.01,
        gamma='scale'
    ),

    # 3. Тюнингованный SVR (Исправление структуры через локальное ядро Gamma=0.5)
    "svr_tuned_gamma": SVR(
        kernel='rbf',
        C=10.0,
        epsilon=0.01,
        gamma=0.5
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
    filename_train = f"ishigami_{name}_train_generated.csv"
    out_train.to_csv(filename_train, index=False)

    # Save test predictions
    out_test = df_test.copy()
    out_test.iloc[:, -1] = pred_test
    filename_test = f"ishigami_{name}_test_generated.csv"
    out_test.to_csv(filename_test, index=False)

    print(f"Saved: {filename_train}")
    print(f"Saved: {filename_test}")