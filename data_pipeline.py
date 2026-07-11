"""
Data Preprocessing & Feature Engineering
Project 2: Fraud Detection Investigator
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RNG = np.random.default_rng(7)


def generate_synthetic_transactions(n=8000, fraud_rate=0.03) -> pd.DataFrame:
    """Synthetic, highly-imbalanced transaction data (mirrors the shape of
    the classic Kaggle 'Credit Card Fraud' dataset without needing the
    284MB download)."""
    n_fraud = int(n * fraud_rate)
    n_legit = n - n_fraud

    def make_block(n_rows, fraud: bool):
        amount = RNG.gamma(2.0, 80 if fraud else 40, n_rows)
        hour = RNG.choice(range(24), n_rows,
                           p=_night_weighted_probs() if fraud else _day_weighted_probs())
        merchant_risk = RNG.beta(5, 2, n_rows) if fraud else RNG.beta(2, 5, n_rows)
        txns_last_hour = RNG.poisson(4 if fraud else 1, n_rows)
        distance_from_home_km = RNG.exponential(300 if fraud else 15, n_rows)
        return pd.DataFrame({
            "amount": amount,
            "hour": hour,
            "merchant_risk_score": merchant_risk,
            "txns_last_hour": txns_last_hour,
            "distance_from_home_km": distance_from_home_km,
            "is_fraud": int(fraud),
        })

    df = pd.concat([make_block(n_legit, False), make_block(n_fraud, True)], ignore_index=True)
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def _night_weighted_probs():
    w = np.array([3 if h < 5 or h > 22 else 1 for h in range(24)], dtype=float)
    return w / w.sum()


def _day_weighted_probs():
    w = np.array([1 if h < 8 or h > 20 else 3 for h in range(24)], dtype=float)
    return w / w.sum()


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_night_txn"] = ((df["hour"] < 5) | (df["hour"] > 22)).astype(int)
    df["velocity_flag"] = (df["txns_last_hour"] >= 3).astype(int)
    df["far_from_home"] = (df["distance_from_home_km"] > 100).astype(int)
    df["amount_log"] = np.log1p(df["amount"])
    return df


def load_and_prepare(test_size=0.2):
    df = generate_synthetic_transactions()
    df = engineer_features(df)

    feature_cols = ["amount_log", "merchant_risk_score", "txns_last_hour",
                     "distance_from_home_km", "is_night_txn", "velocity_flag",
                     "far_from_home"]
    X = df[feature_cols]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    return X_train, X_test, y_train, y_test, scaler, df, feature_cols


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler, df, cols = load_and_prepare()
    print(f"Rows: {len(df)} | Fraud rate: {df['is_fraud'].mean():.2%}")
    df.to_csv("data/transactions.csv", index=False)
    print("Saved data/transactions.csv")
