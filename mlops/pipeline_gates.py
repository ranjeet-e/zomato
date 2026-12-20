"""Part E Task 3: Release gates (data-quality, model, and output) with non-zero exit on failure."""

import argparse
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

from src.features import TARGET_CANCEL, TARGET_ETA


def run_gates(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    min_minority_share: float = 0.05,
    expected_features: int = 39,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    threshold = float(json.loads(Path("models/cancel_threshold.json").read_text())["threshold"])

    # --- 1. Data-quality gate on train_df ---
    X_tr = eta_pipe[:-1].transform(train_df)
    n_nan = int(np.isnan(X_tr).sum())
    if n_nan > 0:
        reasons.append(f"FAIL [data-quality]: {n_nan} missing values remain after imputation")
    if X_tr.shape[1] != expected_features:
        reasons.append(f"FAIL [data-quality]: expected {expected_features} features, got {X_tr.shape[1]}")
    uniq_y = set(train_df[TARGET_CANCEL].dropna().astype(int).unique())
    if uniq_y != {0, 1}:
        reasons.append(f"FAIL [data-quality]: cancelled target not binary ({uniq_y})")
    stds = np.std(X_tr, axis=0)
    const_idx = np.where(stds < 1e-9)[0]
    if len(const_idx) > 0:
        reasons.append(f"FAIL [data-quality]: constant feature column(s) detected at indices {const_idx.tolist()}")
    minority_share = float(train_df[TARGET_CANCEL].mean())
    if minority_share < min_minority_share:
        reasons.append(f"FAIL [data-quality]: minority share {minority_share:.4f} < {min_minority_share:.4f}")

    # --- 2. Model gate on test_df ---
    y_eta_tr = train_df[TARGET_ETA].astype(float)
    y_eta_te = test_df[TARGET_ETA].astype(float)
    y_can_te = test_df[TARGET_CANCEL].astype(int)

    baseline_rmse = float(root_mean_squared_error(y_eta_te, np.full(len(y_eta_te), y_eta_tr.mean())))
    eta_preds = eta_pipe.predict(test_df)
    eta_rmse = float(root_mean_squared_error(y_eta_te, eta_preds))
    cancel_probs = cancel_pipe.predict_proba(test_df)[:, 1]
    cancel_pr_auc = float(average_precision_score(y_can_te, cancel_probs))
    pos_rate = float(y_can_te.mean())

    if eta_rmse > 0.70 * baseline_rmse:
        reasons.append(f"FAIL [model]: ETA RMSE {eta_rmse:.4f} exceeds 70% of baseline ({0.70 * baseline_rmse:.4f})")
    if cancel_pr_auc < 2.0 * pos_rate:
        reasons.append(f"FAIL [model]: Cancel PR-AUC {cancel_pr_auc:.4f} < 2x positive rate ({2.0 * pos_rate:.4f})")
    if np.isnan(eta_preds).any() or np.isnan(cancel_probs).any():
        reasons.append("FAIL [model]: NaN detected in predicted outputs")

    # --- 3. Output gate ---
    cancel_labels = (cancel_probs >= threshold).astype(int)
    if not set(np.unique(cancel_labels)).issubset({0, 1}):
        reasons.append("FAIL [output]: cancel labels outside {0, 1}")
    if not bool((eta_preds > 0).all()):
        reasons.append("FAIL [output]: non-positive ETA prediction found")

    if not reasons:
        reasons.append(
            f"PASS [data-quality]: 0 NaNs, {X_tr.shape[1]} features, 0 constant cols, minority={minority_share:.4f} >= {min_minority_share:.2f}"
        )
        reasons.append(
            f"PASS [model]: ETA RMSE={eta_rmse:.4f} (<= {0.70 * baseline_rmse:.4f}), Cancel PR-AUC={cancel_pr_auc:.4f} (>= {2.0 * pos_rate:.4f}), 0 NaNs"
        )
        reasons.append(
            f"PASS [output]: cancel labels in {{0,1}}, all ETA predictions > 0 (min={float(eta_preds.min()):.2f})"
        )
        return True, reasons

    return False, reasons


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corrupt-constant", action="store_true", help="Force one column constant to test failure")
    parser.add_argument("--min-minority-share", type=float, default=0.05)
    args = parser.parse_args()

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    if args.corrupt_constant:
        train_df = train_df.copy()
        train_df["promo_used"] = 0

    passed, reasons = run_gates(train_df, test_df, min_minority_share=args.min_minority_share)
    for r in reasons:
        print(r)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
