"""
Model Training & Evaluation
Project 2: Fraud Detection Investigator

Uses precision-recall AUC (not plain accuracy) because the classes are
heavily imbalanced -- a naive "always legit" classifier would already
score ~97% accuracy, so accuracy alone is a misleading metric here.
"""
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, average_precision_score,
    roc_auc_score, confusion_matrix, classification_report
)
from data_pipeline import load_and_prepare


def train_and_evaluate():
    X_train, X_test, y_train, y_test, scaler, df, cols = load_and_prepare()
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=400, max_depth=10, min_samples_leaf=3,
        class_weight="balanced_subsample", random_state=42, n_jobs=-1
    )
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    y_proba = model.predict_proba(X_test_s)[:, 1]

    metrics = {
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "avg_precision (PR-AUC)": average_precision_score(y_test, y_proba),
    }

    print("=== Evaluation Metrics (imbalanced-aware) ===")
    for k, v in metrics.items():
        print(f"{k:>25}: {v:.4f}")
    print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))
    print("\n", classification_report(y_test, y_pred))

    joblib.dump({"model": model, "scaler": scaler, "cols": cols}, "fraud_model.joblib")
    print("\nSaved fraud_model.joblib")
    return model, metrics


if __name__ == "__main__":
    train_and_evaluate()
