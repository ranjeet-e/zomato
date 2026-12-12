import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import (
    TARGET_CANCEL,
    build_eta_preprocessor,
    build_features,
    make_feature_transformer,
)

# 1. Load the Part A train/test splits
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")
y_train = train_df[TARGET_CANCEL].astype(int)
y_test = test_df[TARGET_CANCEL].astype(int)
freq_counts = train_df["restaurant_id"].value_counts().to_dict()

# 2. Task 9: Class counts, dummy accuracy, and no-skill PR-AUC
n_tr_neg, n_tr_pos = int((y_train == 0).sum()), int((y_train == 1).sum())
n_te_neg, n_te_pos = int((y_test == 0).sum()), int((y_test == 1).sum())
dummy_acc = float((y_test == 0).mean())
no_skill_pr_auc = float(y_test.mean())

print(f"Train counts -> not cancelled (0): {n_tr_neg} | cancelled (1): {n_tr_pos} ({y_train.mean():.4f})")
print(f"Test  counts -> not cancelled (0): {n_te_neg} | cancelled (1): {n_te_pos} ({y_test.mean():.4f})")
print(f"Dummy 'never cancelled' test accuracy: {dummy_acc:.4f}")
print(f"No-skill PR-AUC (positive rate):       {no_skill_pr_auc:.2f}")

# 3. Task 10: Deliberate leakage demonstration (add refund_issued & delivery_time_min)
X_tr_clean = build_features(train_df, freq_counts)
X_te_clean = build_features(test_df, freq_counts)

X_tr_leaky = X_tr_clean.copy()
X_te_leaky = X_te_clean.copy()
X_tr_leaky["refund_issued"] = train_df["refund_issued"].astype(float)
X_tr_leaky["delivery_time_min"] = train_df["delivery_time_min"].astype(float)
X_te_leaky["refund_issued"] = test_df["refund_issued"].astype(float)
X_te_leaky["delivery_time_min"] = test_df["delivery_time_min"].astype(float)

leaky_pre = Pipeline([
    ("pre", build_eta_preprocessor(scale_numeric=True, drop_first=True)),
])
X_tr_pre = leaky_pre.fit_transform(X_tr_clean)
X_te_pre = leaky_pre.transform(X_te_clean)

leak_scaler = StandardScaler()
X_tr_leak_cols = leak_scaler.fit_transform(X_tr_leaky[["refund_issued", "delivery_time_min"]])
X_te_leak_cols = leak_scaler.transform(X_te_leaky[["refund_issued", "delivery_time_min"]])

X_tr_full_leaky = np.hstack([X_tr_pre, X_tr_leak_cols])
X_te_full_leaky = np.hstack([X_te_pre, X_te_leak_cols])

leaky_clf = LogisticRegression(max_iter=1000, random_state=42)
leaky_clf.fit(X_tr_full_leaky, y_train)
leaky_probs = leaky_clf.predict_proba(X_te_full_leaky)[:, 1]
print(f"Leaky LogisticRegression Test ROC-AUC (with refund_issued & delivery_time_min): {roc_auc_score(y_test, leaky_probs):.4f}")

from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

def eval_classifier_at_05(name: str, clf, show_five: bool = False) -> None:
    """Fit on train_df, evaluate at threshold 0.5 on test_df, and verify metrics by hand."""
    pipe = Pipeline([
        ("feat", make_feature_transformer(freq_counts)),
        ("pre", build_eta_preprocessor(scale_numeric=True, drop_first=True)),
        ("model", clf),
    ])
    pipe.fit(train_df, y_train)
    probs = pipe.predict_proba(test_df)[:, 1]
    preds = pipe.predict(test_df)

    cm = confusion_matrix(y_test, preds)
    tn, fp, fn, tp = cm.ravel()

    # Library metrics
    lib_p = float(precision_score(y_test, preds, zero_division=0))
    lib_r = float(recall_score(y_test, preds, zero_division=0))
    lib_f1 = float(f1_score(y_test, preds, zero_division=0))

    # Hand-computed from confusion matrix cells
    hand_p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    hand_r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    hand_f1 = (2 * hand_p * hand_r) / (hand_p + hand_r) if (hand_p + hand_r) > 0 else 0.0

    assert abs(hand_p - lib_p) < 1e-9, "Precision mismatch"
    assert abs(hand_r - lib_r) < 1e-9, "Recall mismatch"
    assert abs(hand_f1 - lib_f1) < 1e-9, "F1 mismatch"

    print(f"\n--- {name} (threshold = 0.5) ---")
    print(f"Confusion matrix [[TN={tn}, FP={fp}], [FN={fn}, TP={tp}]]")
    print(f"Precision: {lib_p:.4f} (hand: {hand_p:.4f}) | Recall: {lib_r:.4f} (hand: {hand_r:.4f}) | F1: {lib_f1:.4f} (hand: {hand_f1:.4f})")

    if show_five:
        sample5 = pd.DataFrame({
            "actual": y_test.iloc[:5].to_numpy(),
            "pred_class_05": preds[:5],
            "pred_prob": np.round(probs[:5], 4),
        })
        print("\n5 test orders (class vs probability):\n", sample5.to_string(index=False))

eval_classifier_at_05("LogisticRegression (default)", LogisticRegression(max_iter=1000, random_state=42), show_five=True)
eval_classifier_at_05("LogisticRegression (balanced)", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer
from sklearn.model_selection import StratifiedKFold, cross_validate
from xgboost import XGBClassifier

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
neg_pos_ratio = float((y_train == 0).sum() / (y_train == 1).sum())

candidates = {
    "(a) LR default": Pipeline([
        ("feat", make_feature_transformer(freq_counts)),
        ("pre", build_eta_preprocessor(scale_numeric=True, drop_first=True)),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ]),
    "(b) LR balanced": Pipeline([
        ("feat", make_feature_transformer(freq_counts)),
        ("pre", build_eta_preprocessor(scale_numeric=True, drop_first=True)),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
    ]),
    "(c) LR + SMOTE": ImbPipeline([
        ("feat", make_feature_transformer(freq_counts)),
        ("pre", build_eta_preprocessor(scale_numeric=True, drop_first=True)),
        ("smote", SMOTE(random_state=42)),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ]),
    "(d) RF balanced": Pipeline([
        ("feat", make_feature_transformer(freq_counts)),
        ("pre", build_eta_preprocessor(scale_numeric=False, drop_first=False)),
        ("model", RandomForestClassifier(
            n_estimators=200, min_samples_leaf=10, class_weight="balanced", random_state=42, n_jobs=-1
        )),
    ]),
    "(e) XGBoost weighted": Pipeline([
        ("feat", make_feature_transformer(freq_counts)),
        ("pre", build_eta_preprocessor(scale_numeric=False, drop_first=False)),
        ("model", XGBClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=neg_pos_ratio, eval_metric="logloss",
            random_state=42, n_jobs=-1,
        )),
    ]),
}

scoring = {
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
}

cv_rows = []
for label, pipe in candidates.items():
    res = cross_validate(pipe, train_df, y_train, cv=skf, scoring=scoring, n_jobs=-1)
    cv_rows.append({
        "approach": label,
        "precision": float(res["test_precision"].mean()),
        "recall": float(res["test_recall"].mean()),
        "f1": float(res["test_f1"].mean()),
        "pr_auc_mean": float(res["test_pr_auc"].mean()),
        "pr_auc_std": float(res["test_pr_auc"].std()),
        "roc_auc": float(res["test_roc_auc"].mean()),
    })

cv_table = pd.DataFrame(cv_rows).sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)
print("\nStratified 5-fold CV comparison (sorted by PR-AUC):")
print(cv_table.round(4).to_string(index=False))

best_name = cv_table.loc[0, "approach"]
gap = float(cv_table.loc[0, "pr_auc_mean"] - cv_table.loc[1, "pr_auc_mean"])
print(f"\nBest by CV PR-AUC: {best_name} | gap to #2: {gap:.4f} (top fold std: {cv_table.loc[0, 'pr_auc_std']:.4f})")

import json
from pathlib import Path
from sklearn.metrics import average_precision_score
from sklearn.model_selection import cross_val_predict
from sklearn.tree import DecisionTreeClassifier, export_text

# 4. Task 13: Unpruned vs Pruned Decision Tree + Root Gini verification
tree_prep = Pipeline([
    ("feat", make_feature_transformer(freq_counts)),
    ("pre", build_eta_preprocessor(scale_numeric=False, drop_first=False)),
])
X_tr_tree = tree_prep.fit_transform(train_df)
X_te_tree = tree_prep.transform(test_df)
tree_feat_names = list(tree_prep.named_steps["pre"].get_feature_names_out())

dt_full = DecisionTreeClassifier(criterion="gini", random_state=42)
dt_full.fit(X_tr_tree, y_train)
dt_full_tr_pr = float(average_precision_score(y_train, dt_full.predict_proba(X_tr_tree)[:, 1]))
dt_full_te_pr = float(average_precision_score(y_test, dt_full.predict_proba(X_te_tree)[:, 1]))

dt_pruned = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=20, random_state=42)
dt_pruned.fit(X_tr_tree, y_train)
dt_pruned_tr_pr = float(average_precision_score(y_train, dt_pruned.predict_proba(X_tr_tree)[:, 1]))
dt_pruned_te_pr = float(average_precision_score(y_test, dt_pruned.predict_proba(X_te_tree)[:, 1]))

# Hand-computed root Gini impurity: 1 - (p0^2 + p1^2)
p0 = float((y_train == 0).mean())
p1 = float((y_train == 1).mean())
hand_root_gini = 1.0 - (p0 ** 2 + p1 ** 2)
lib_root_gini = float(dt_pruned.tree_.impurity[0])
assert abs(hand_root_gini - lib_root_gini) < 1e-9, "Root Gini mismatch"

print(f"\nDecisionTree (unpruned) -> Train PR-AUC: {dt_full_tr_pr:.4f} | Test PR-AUC: {dt_full_te_pr:.4f} | Gap: {dt_full_tr_pr - dt_full_te_pr:.4f}")
print(f"DecisionTree (pruned)   -> Train PR-AUC: {dt_pruned_tr_pr:.4f} | Test PR-AUC: {dt_pruned_te_pr:.4f} | Gap: {dt_pruned_tr_pr - dt_pruned_te_pr:.4f}")
print(f"Root Gini impurity -> hand: {hand_root_gini:.9f} | library: {lib_root_gini:.9f}")
print("\nPruned Decision Tree rules (depth <= 4):")
print(export_text(dt_pruned, feature_names=tree_feat_names, max_depth=4))

# 5. Task 14: Cost-based threshold tuning using OOF probabilities of best model
best_pipe = candidates[best_name]
oof_probs = cross_val_predict(best_pipe, train_df, y_train, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]

def expected_cost_per_1000(y_true, y_pred) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return float((120 * fn + 15 * fp) / len(y_true) * 1000.0)

thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
best_t, best_oof_cost = 0.5, float("inf")
for t in thresholds:
    c = expected_cost_per_1000(y_train, (oof_probs >= t).astype(int))
    if c < best_oof_cost:
        best_t, best_oof_cost = float(t), c

print(f"Chosen threshold from train OOF cost sweep: {best_t:.2f} (OOF cost: INR {best_oof_cost:.2f} / 1,000 orders)")

# Fit best_pipe on full train_df and evaluate once on test_df at best_t vs 0.50
best_pipe.fit(train_df, y_train)
test_probs = best_pipe.predict_proba(test_df)[:, 1]

for label, t in [("Chosen threshold", best_t), ("Default 0.50", 0.50)]:
    preds = (test_probs >= t).astype(int)
    cm = confusion_matrix(y_test, preds)
    tn, fp, fn, tp = cm.ravel()
    p = precision_score(y_test, preds, zero_division=0)
    r = recall_score(y_test, preds, zero_division=0)
    cost = expected_cost_per_1000(y_test, preds)
    print(f"Test @ {t:.2f} ({label:16s}) -> Cost: INR {cost:7.2f}/1k | Recall: {r:.4f} | Precision: {p:.4f} | CM [[{tn},{fp}],[{fn},{tp}]]")

Path("models").mkdir(parents=True, exist_ok=True)
Path("models/cancel_threshold.json").write_text(
    json.dumps({"threshold": best_t, "fn_cost_inr": 120, "fp_cost_inr": 15, "model": best_name}, indent=2),
    encoding="utf-8",
)

import hashlib
import joblib
import shap

# 6. Task 15: SHAP TreeExplainer on XGBoost
xgb_pipe = candidates["(e) XGBoost weighted"]
xgb_pipe.fit(train_df, y_train)
xgb_model = xgb_pipe.named_steps["model"]
xgb_feat_names = list(xgb_pipe.named_steps["pre"].get_feature_names_out())
X_te_xgb = xgb_pipe[:-1].transform(test_df)
xgb_probs = xgb_model.predict_proba(X_te_xgb)[:, 1]
raw_margins = xgb_model.predict(X_te_xgb, output_margin=True)

explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_te_xgb)
base_value = float(explainer.expected_value)

# Global top 5 features by mean |SHAP|
mean_abs_shap = pd.Series(np.abs(shap_values).mean(axis=0), index=xgb_feat_names).sort_values(ascending=False)
print("\nTop 5 global features by mean |SHAP|:")
print(mean_abs_shap.head(5).round(4))

# Three test orders: highest, median, lowest predicted risk
order_indices = {
    "Highest risk": int(np.argmax(xgb_probs)),
    "Median risk": int(np.argsort(xgb_probs)[len(xgb_probs) // 2]),
    "Lowest risk": int(np.argmin(xgb_probs)),
}

for tag, idx in order_indices.items():
    row_shap = shap_values[idx]
    reconstructed = float(base_value + row_shap.sum())
    actual_margin = float(raw_margins[idx])
    diff = abs(reconstructed - actual_margin)
    assert diff < 1e-4, f"SHAP additivity failed for {tag}: diff={diff}"

    s_series = pd.Series(row_shap, index=xgb_feat_names)
    top3_shap = s_series.reindex(s_series.abs().sort_values(ascending=False).index[:3])
    print(f"\n[{tag}] test_idx={idx} | prob={xgb_probs[idx]:.4f} | actual={int(y_test.iloc[idx])}")
    print(f"  base_value={base_value:.4f} | base+sum(SHAP)={reconstructed:.4f} | raw_margin={actual_margin:.4f} (diff={diff:.2e})")
    for fname, val in top3_shap.items():
        print(f"    {fname:24s}: {val:+.4f}")

# 7. Task 16: Save best Stage 2 pipeline (best_pipe already fitted on full train_df)
cancel_path = Path("models/cancel_pipeline.joblib")
joblib.dump(best_pipe, cancel_path, compress=3)
cancel_kb = cancel_path.stat().st_size / 1024.0
cancel_sha256 = hashlib.sha256(cancel_path.read_bytes()).hexdigest()

reloaded_cancel = joblib.load(cancel_path)
reload_diff = float(np.max(np.abs(reloaded_cancel.predict_proba(test_df.head(5))[:, 1] - test_probs[:5])))
assert reload_diff < 1e-9, f"Reload mismatch: {reload_diff}"
print(f"\nSaved {cancel_path} ({cancel_kb:.1f} KB, < 25 MB) | SHA-256: {cancel_sha256}")
print(f"Reload 5-row prob max diff: {reload_diff:.2e}")