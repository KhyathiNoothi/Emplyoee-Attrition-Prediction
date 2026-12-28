"""Reproducible multi-dataset training pipeline for Employee Attrition Prediction.

Usage:
    python training/train_pipeline.py \
        --datasets dataset/ibm_hr.csv path/to/extra_hr.csv \
        --output-dir backend \
        --n-iter 50

Supports combining the IBM HR Analytics dataset with additional HR CSV datasets
that share the target column (`Attrition` with Yes/No or 1/0) and compatible
feature columns (missing optional fields are imputed safely with medians/modes).
"""

import argparse
import json
import os
from datetime import datetime, timezone
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from xgboost import XGBClassifier

DROP_COLS = ["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"]
NOMINAL_COLS = ["Department", "EducationField", "JobRole", "MaritalStatus"]
TRAVEL_MAP = {"Non-Travel": 0, "Travel_Rarely": 1, "Travel_Frequently": 2}
MONITORED_NUMERIC = [
    "MonthlyIncome",
    "TotalWorkingYears",
    "YearsWithCurrManager",
    "YearsInCurrentRole",
    "WorkLifeBalance",
    "JobLevel",
    "StockOptionLevel",
    "NumCompaniesWorked",
    "Age",
    "DistanceFromHome",
    "YearsAtCompany",
    "YearsSinceLastPromotion",
]


def load_and_combine_datasets(paths: List[str]) -> pd.DataFrame:
    frames = []
    for path in paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Dataset file not found: {path}")
        df = pd.read_csv(path)
        if "Attrition" not in df.columns:
            raise ValueError(f"Dataset '{path}' is missing required target column 'Attrition'.")
        df["_source"] = os.path.basename(path)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True, sort=False)
    # Normalize target to binary 1/0
    target = combined["Attrition"].astype(str).str.strip().str.lower()
    combined["Attrition"] = target.map({"yes": 1, "1": 1, "true": 1, "no": 0, "0": 0, "false": 0})
    combined = combined.dropna(subset=["Attrition"])
    combined["Attrition"] = combined["Attrition"].astype(int)
    return combined


def prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, dict]:
    work = df.copy()
    source_names = sorted(work["_source"].unique().tolist()) if "_source" in work.columns else []
    for col in DROP_COLS + ["_source"]:
        if col in work.columns:
            work = work.drop(columns=[col])

    # Capture raw baseline statistics BEFORE encoding for automated drift monitoring
    numeric_stats = {}
    for col in MONITORED_NUMERIC:
        if col in work.columns:
            series = pd.to_numeric(work[col], errors="coerce").dropna()
            if len(series) > 0:
                numeric_stats[col] = {
                    "mean": round(float(series.mean()), 4),
                    "std": round(float(series.std(ddof=0)) or 1.0, 4),
                }

    overtime_series = work["OverTime"].astype(str).str.strip().str.lower().map({"yes": 1, "1": 1, "no": 0, "0": 0})
    overtime_rate = round(float(overtime_series.dropna().mean()), 4) if overtime_series.notna().any() else 0.283

    y = work["Attrition"].astype(int)
    X = work.drop(columns=["Attrition"])

    # Fill missing values safely when merging heterogeneous HR datasets
    for col in X.columns:
        if X[col].isna().any():
            if pd.api.types.is_numeric_dtype(X[col]):
                X[col] = X[col].fillna(X[col].median())
            else:
                mode = X[col].mode(dropna=True)
                X[col] = X[col].fillna(mode.iloc[0] if not mode.empty else "Other")

    # Match inference encoding exactly
    if "Gender" in X.columns:
        X["Gender"] = X["Gender"].astype(str).str.strip().map({"Male": 1, "Female": 0}).fillna(1)
    if "OverTime" in X.columns:
        X["OverTime"] = X["OverTime"].astype(str).str.strip().map({"Yes": 1, "No": 0}).fillna(0)
    if "BusinessTravel" in X.columns:
        X["BusinessTravel"] = X["BusinessTravel"].astype(str).str.strip().map(TRAVEL_MAP).fillna(1)

    present_nominal = [c for c in NOMINAL_COLS if c in X.columns]
    X_encoded = pd.get_dummies(X, columns=present_nominal).astype(float)

    baseline_info = {
        "dataset_name": ", ".join(source_names) if source_names else "Combined HR Dataset",
        "dataset_rows": int(len(work)),
        "positive_rate": round(float(y.mean()), 4),
        "overtime_rate": overtime_rate,
        "numeric_features": numeric_stats,
        "trained_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    return X_encoded, y, baseline_info


def tune_and_evaluate(X: pd.DataFrame, y: pd.Series, n_iter: int = 50, random_state: int = 42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    neg = int((y_train == 0).sum())
    pos = max(int((y_train == 1).sum()), 1)
    scale_pos_weight = neg / pos

    base = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        n_jobs=-1,
    )

    param_dist = {
        "n_estimators": [150, 250, 350, 450],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.02, 0.05, 0.08, 0.12],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.75, 0.9, 1.0],
        "min_child_weight": [1, 3, 5],
        "gamma": [0.0, 0.1, 0.25, 0.5],
        "reg_alpha": [0.0, 0.1, 0.5, 1.0],
        "reg_lambda": [1.0, 1.5, 2.5, 5.0],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        estimator=base,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=cv,
        random_state=random_state,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    # Optimize classification threshold using precision-recall F1 maximum
    y_proba = best_model.predict_proba(X_test)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / np.clip(precisions[:-1] + recalls[:-1], 1e-9, None)
    best_idx = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_idx])

    y_pred = (y_proba >= best_threshold).astype(int)
    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
    }
    expected_leave_rate = round(float(y_pred.mean()), 4)
    return best_model, best_threshold, metrics, expected_leave_rate, search.best_params_


def main():
    parser = argparse.ArgumentParser(description="Train tuned XGBoost attrition model on one or more HR CSV datasets.")
    parser.add_argument("--datasets", nargs="+", required=True, help="One or more HR CSV dataset paths.")
    parser.add_argument("--output-dir", default="backend", help="Directory to write model artifacts & metadata.")
    parser.add_argument("--n-iter", type=int, default=50, help="RandomizedSearchCV iterations.")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    print(f"Loading {len(args.datasets)} dataset(s)...")
    raw_df = load_and_combine_datasets(args.datasets)
    print(f"Combined rows: {len(raw_df)} | Attrition rate: {raw_df['Attrition'].mean() * 100:.2f}%")

    X, y, baseline_info = prepare_features(raw_df)
    model, threshold, metrics, expected_leave_rate, best_params = tune_and_evaluate(
        X, y, n_iter=args.n_iter, random_state=args.random_state
    )

    os.makedirs(args.output_dir, exist_ok=True)
    joblib.dump(model, os.path.join(args.output_dir, "xgb_attrition_model.pkl"))
    joblib.dump(list(X.columns), os.path.join(args.output_dir, "model_columns.pkl"))
    joblib.dump(threshold, os.path.join(args.output_dir, "decision_threshold.pkl"))
    joblib.dump(NOMINAL_COLS, os.path.join(args.output_dir, "nominal_cols.pkl"))

    metadata = {
        **baseline_info,
        "expected_predicted_leave_rate": expected_leave_rate,
        "threshold": round(threshold, 4),
        "model_metrics": metrics,
        "best_params": best_params,
    }
    metadata_path = os.path.join(args.output_dir, "model_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    print("Training complete!")
    print(f"Saved artifacts to: {args.output_dir}")
    print(f"Optimal threshold: {threshold:.4f}")
    print(f"Test metrics: {json.dumps(metrics)}")


if __name__ == "__main__":
    main()
