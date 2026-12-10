"""Gradient Boosting — Maintenance Required Prediction.

Modeling workflow using `HistGradientBoostingClassifier` on cleaned sensor readings,
excluding leaky/downstream columns and evaluating with class-imbalance-aware metrics.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split


def main() -> None:
    # Load cleaned dataset
    data_path = Path("ProjectData") / "proj_machine_readings.csv"
    df_clean = pd.read_csv(data_path)

    # 1. Prepare Leak-Free Features (X) and Target (y)
    # Drop leaky/downstream diagnostic columns (anomaly_flag, downtime_risk,
    # predicted_remaining_life, failure_type, machine_status) and raw timestamp
    # so the model learns only from pre-diagnostic sensor telemetry.
    target = "maintenance_required"
    feature_cols = [
        "temperature",
        "vibration",
        "humidity",
        "pressure",
        "energy_consumption",
        # add "hour", "day_of_week", etc. here if you engineered them
    ]
    print("Features used:", feature_cols)

    X = df_clean[feature_cols].copy()
    y = df_clean[target].astype(int).copy()
    print("X shape:", X.shape, "| Positive rate:", round(y.mean(), 4))

    # 2. Stratified Train / Test Split
    # Hold out 20% of the data with stratification to preserve the ~19.7% positive
    # maintenance rate across splits.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )
    print("Train shape:", X_train.shape, "| Test shape:", X_test.shape)

    # 3. Baseline Cross-Validation (HistGradientBoostingClassifier)
    # Evaluate with 5-fold stratified CV using PR-AUC (average_precision),
    # Recall, Precision, F1, and ROC-AUC.
    baseline_gb = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=300,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=42,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
        "recall": "recall",
        "precision": "precision",
        "f1": "f1",
    }

    cv_scores = cross_validate(
        baseline_gb, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1
    )

    for name in scoring:
        vals = cv_scores[f"test_{name}"]
        print(f"{name:10s}: {vals.mean():.4f} +/- {vals.std():.4f}")

    # 4. Holdout Evaluation & Threshold Tuning
    # Fit on the full training set, inspect default (0.50) predictions on the test set,
    # and check how shifting the probability threshold trades precision for recall.
    baseline_gb.fit(X_train, y_train)
    y_test_proba = baseline_gb.predict_proba(X_test)[:, 1]
    y_test_pred_default = (y_test_proba >= 0.50).astype(int)

    print("Test PR-AUC :", round(average_precision_score(y_test, y_test_proba), 4))
    print("Test ROC-AUC:", round(roc_auc_score(y_test, y_test_proba), 4))
    print("\nDefault threshold (0.50):")
    print(classification_report(y_test, y_test_pred_default, digits=4))

    for thresh in [0.35, 0.40, 0.45, 0.50, 0.55]:
        preds = (y_test_proba >= thresh).astype(int)
        print(
            f"Threshold {thresh:.2f} -> "
            f"Recall: {recall_score(y_test, preds, zero_division=0):.4f} | "
            f"Precision: {precision_score(y_test, preds, zero_division=0):.4f} | "
            f"F1: {f1_score(y_test, preds, zero_division=0):.4f}"
        )

    # 5. Precision-Recall Curve
    # Visualize the trade-off between precision and recall across decision thresholds
    # on the test set.
    precisions, recalls, _ = precision_recall_curve(y_test, y_test_proba)
    ap = average_precision_score(y_test, y_test_proba)

    plt.figure(figsize=(7, 4.5))
    plt.plot(recalls, precisions, label=f"HistGradientBoosting (AP = {ap:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve — Maintenance Required")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # 6. Inspect False Positives and False Negatives
    # Examine the error counts, confusion matrix, and sample rows where the model
    # raised a false alarm (FP) or missed a maintenance case (FN).
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_test_pred_default,
        display_labels=["No Maint (0)", "Maint Req (1)"],
        ax=ax,
        cmap="Blues",
    )
    ax.set_title("Confusion Matrix (Threshold = 0.50)")
    plt.tight_layout()
    plt.show()

    results_df = X_test.copy()
    results_df["actual"] = y_test.values
    results_df["pred"] = y_test_pred_default
    results_df["pred_proba"] = y_test_proba

    fp_df = results_df[(results_df["actual"] == 0) & (results_df["pred"] == 1)]
    fn_df = results_df[(results_df["actual"] == 1) & (results_df["pred"] == 0)]

    print(f"False Positives (FP): {len(fp_df)} | False Negatives (FN): {len(fn_df)}")

    print("\n--- Sample False Positives (False Alarms) ---")
    print(fp_df.head(5).to_string())

    print("\n--- Sample False Negatives (Missed Maintenance) ---")
    print(fn_df.head(5).to_string())

    # 7. Next Experiments (Features & Hyperparameters)
    # Test candidate changes one at a time against the 5-fold CV baseline above:
    # - Try class_weight=None vs. class_weight="balanced"
    # - Tune max_leaf_nodes, min_samples_leaf, learning_rate, and l2_regularization
    # - Test domain/sensor features (computed strictly without leakage)
    exp_gb = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=400,
        max_leaf_nodes=63,
        min_samples_leaf=30,
        l2_regularization=2.0,
        class_weight="balanced",
        random_state=42,
    )

    exp_scores = cross_validate(
        exp_gb, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1
    )
    for name in scoring:
        vals = exp_scores[f"test_{name}"]
        print(f"[Exp] {name:10s}: {vals.mean():.4f} +/- {vals.std():.4f}")


if __name__ == "__main__":
    main()
