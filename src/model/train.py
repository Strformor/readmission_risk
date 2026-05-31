"""Train and evaluate the readmission-risk model.

Reports the metrics that actually matter on an imbalanced problem (PR-AUC first,
ROC-AUC second, calibration, subgroup fairness) and logs everything to MLflow.
Trains a logistic-regression baseline and an XGBoost model so the lift from the
stronger model is explicit. The chosen pipeline is saved for the scoring API.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)
from xgboost import XGBClassifier

from src.features.pipeline import (TARGET, build_features, full_pipeline,
                                   patient_level_split)

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "diabetes.duckdb"
MODEL_PATH = ROOT / "data" / "model.joblib"
SENSITIVE_ATTRS = ["race", "gender"]


def load() -> pd.DataFrame:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("SELECT * FROM encounters").df()
    con.close()
    return df


def evaluate(name, pipe, X_test, y_test) -> dict:
    proba = pipe.predict_proba(X_test)[:, 1]
    metrics = {
        "pr_auc": average_precision_score(y_test, proba),   # primary
        "roc_auc": roc_auc_score(y_test, proba),            # secondary
        "brier": brier_score_loss(y_test, proba),           # calibration
        "base_rate": float(y_test.mean()),
    }
    print(f"\n[{name}]")
    print(f"  PR-AUC  : {metrics['pr_auc']:.4f}  (base rate {metrics['base_rate']:.4f})")
    print(f"  ROC-AUC : {metrics['roc_auc']:.4f}")
    print(f"  Brier   : {metrics['brier']:.4f}  (lower = better calibrated)")
    return metrics, proba


def fairness_report(X_test, y_test, proba) -> None:
    """Subgroup recall at a fixed operating threshold -> disparate-impact check."""
    threshold = 0.30  # higher-recall operating point (cost-sensitive, not 0.5)
    pred = (proba >= threshold).astype(int)
    df = X_test.copy()
    df["_y"], df["_pred"] = y_test.values, pred
    print(f"\n[Fairness @ threshold {threshold}] subgroup recall (TP / actual-positives)")
    for attr in SENSITIVE_ATTRS:
        print(f"  by {attr}:")
        for val, g in df.groupby(attr):
            pos = g["_y"].sum()
            if pos == 0:
                continue
            recall = g.loc[g["_y"] == 1, "_pred"].mean()
            print(f"    {str(val):<20} n={len(g):>6}  recall={recall:.3f}")


def main() -> None:
    mlflow.set_tracking_uri(f"file://{ROOT / 'mlruns'}")
    mlflow.set_experiment("readmission-risk")

    print("Loading data...")
    df = load()
    train_df, test_df = patient_level_split(df)
    print(f"  train={len(train_df):,}  test={len(test_df):,} "
          f"(patient-level split, no leakage)")

    y_train = train_df[TARGET]
    y_test = test_df[TARGET]
    sample_engineered = build_features(train_df.head(200))

    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    print(f"  scale_pos_weight = {pos_weight:.2f}")

    models = {
        "logreg_baseline": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "xgboost": XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=pos_weight, eval_metric="aucpr",
            n_jobs=-1, random_state=42,
        ),
    }

    best_name, best_pr, best_pipe, best_proba = None, -1.0, None, None
    for name, est in models.items():
        with mlflow.start_run(run_name=name):
            pipe = full_pipeline(sample_engineered, est)
            pipe.fit(train_df, y_train)
            metrics, proba = evaluate(name, pipe, test_df, y_test)
            mlflow.log_params({"model": name, "scale_pos_weight": pos_weight})
            mlflow.log_metrics(metrics)
            if metrics["pr_auc"] > best_pr:
                best_name, best_pr = name, metrics["pr_auc"]
                best_pipe, best_proba = pipe, proba

    print(f"\nBest model: {best_name} (PR-AUC {best_pr:.4f})")
    fairness_report(test_df, y_test, best_proba)

    joblib.dump({"pipeline": best_pipe, "model_name": best_name}, MODEL_PATH)
    print(f"\nSaved best pipeline -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
