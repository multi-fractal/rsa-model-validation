"""
generate_ishigami.py

Generate independent training and test datasets
for the Ishigami benchmark function (with optional noise features).

Output files:
    ishigami_train.csv
    ishigami_test.csv
    ishigami_train_noisy.csv
    ishigami_test_noisy.csv
"""

import numpy as np
import pandas as pd


# ==========================================================
# Ishigami function
# ==========================================================

def ishigami_function(X, a=7, b=0.1):
    """
    Ishigami function.

    Parameters
    ----------
    X : ndarray, shape (n_samples, >=3)

    a : float
        Parameter a

    b : float
        Parameter b

    Returns
    -------
    ndarray
        Function values
    """

    x1 = X[:, 0]
    x2 = X[:, 1]
    x3 = X[:, 2]

    y = (
        np.sin(x1)
        + a * np.sin(x2) ** 2
        + b * x3 ** 4 * np.sin(x1)
    )

    return y


# ==========================================================
# Generate datasets
# ==========================================================

def generate_ishigami_data(
        n_samples,
        a=7,
        b=0.1,
        seed=42,
        n_noise=0
):
    """
    Generate Ishigami dataset with optional noise features.

    Parameters
    ----------
    n_samples : int
        Number of samples

    a, b : float
        Ishigami parameters

    seed : int
        Random seed

    n_noise : int
        Number of irrelevant noise features to add

    Returns
    -------
    pandas.DataFrame
    """

    rng = np.random.default_rng(seed)

    # Generate true input variables
    X_true = rng.uniform(
        low=-np.pi,
        high=np.pi,
        size=(n_samples, 3)
    )

    # Calculate true response
    y = ishigami_function(
        X_true,
        a=a,
        b=b
    )

    columns = ["x1", "x2", "x3"]

    if n_noise > 0:
        X_noise = rng.uniform(
            low=-np.pi,
            high=np.pi,
            size=(n_samples, n_noise)
        )
        X = np.column_stack([X_true, X_noise])
        for i in range(n_noise):
            columns.append(f"noise_{i+1}")
    else:
        X = X_true

    df = pd.DataFrame(X, columns=columns)
    df["y"] = y

    return df


# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":

    N_TRAIN = 5000
    N_TEST = 5000
    SEED = 42
    N_NOISE_FEATURES = 7  # Добавляем 7 шумовых признаков для эксперимента с рецензентом

    # 1. Clean datasets
    df_train = generate_ishigami_data(n_samples=N_TRAIN, seed=SEED, n_noise=0)
    df_test = generate_ishigami_data(n_samples=N_TEST, seed=SEED + 1, n_noise=0)

    df_train.to_csv("ishigami_train.csv", index=False)
    df_test.to_csv("ishigami_test.csv", index=False)

    # 2. Noisy datasets (для демонстрации слепоты R² и силы RSA)
    df_train_noisy = generate_ishigami_data(n_samples=N_TRAIN, seed=SEED, n_noise=N_NOISE_FEATURES)
    df_test_noisy = generate_ishigami_data(n_samples=N_TEST, seed=SEED + 1, n_noise=N_NOISE_FEATURES)

    df_train_noisy.to_csv("ishigami_train_noisy.csv", index=False)
    df_test_noisy.to_csv("ishigami_test_noisy.csv", index=False)

    print("Datasets successfully generated and saved (Clean & Noisy).")