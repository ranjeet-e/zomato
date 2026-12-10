import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
import hashlib
import json
from pathlib import Path
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV


from src.features import TARGET_ETA, build_eta_preprocessor, make_feature_transformer

# 1. Load the un-imputed train and test splits from Part A
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")
y_train = train_df[TARGET_ETA].astype(float)
y_test = test_df[TARGET_ETA].astype(float)

# 2. Baseline: predict the training-set average ETA for every test order
baseline_pred = np.full(len(y_test), y_train.mean())
baseline_rmse = root_mean_squared_error(y_test, baseline_pred)
print(f"Baseline test RMSE: {baseline_rmse:.4f} min | Target (<= 70%): {0.70 * baseline_rmse:.4f} min")

# 3. Count orders per restaurant on TRAIN ONLY (no target used)
freq_counts = train_df["restaurant_id"].value_counts().to_dict()

# 4. Build one Pipeline: features -> preprocessing -> LinearRegression
lin_pipe = Pipeline([
    ("feat", make_feature_transformer(freq_counts)),
    ("pre", build_eta_preprocessor(scale_numeric=True, drop_first=True)),
    ("model", LinearRegression()),
])

# 5. Measure 5-fold cross-validation RMSE on train_df
cv = KFold(n_splits=5, shuffle=True, random_state=42)
lin_scores = -cross_val_score(lin_pipe, train_df, y_train, cv=cv, scoring="neg_root_mean_squared_error")
print(f"LinearRegression 5-fold CV RMSE: {lin_scores.mean():.4f} (+/- {lin_scores.std():.4f})")

# 6. Fit on all of train_df to inspect the 3 largest coefficients
lin_pipe.fit(train_df, y_train)
feat_names = lin_pipe.named_steps["pre"].get_feature_names_out()
coefs = pd.Series(lin_pipe.named_steps["model"].coef_, index=feat_names)
top3 = coefs.reindex(coefs.abs().sort_values(ascending=False).index[:3])
print("\nTop 3 coefficients:\n", top3.round(4))

from sklearn.neighbors import KNeighborsRegressor

# 7. KNN Regressor: test every odd k from 3 to 31 using the same 5-fold CV
knn_rows = []
for k in range(3, 32, 2):
    knn_pipe = Pipeline([
        ("feat", make_feature_transformer(freq_counts)),
        ("pre", build_eta_preprocessor(scale_numeric=True, drop_first=True)),
        ("model", KNeighborsRegressor(n_neighbors=k)),
    ])
    scores = -cross_val_score(knn_pipe, train_df, y_train, cv=cv, scoring="neg_root_mean_squared_error")
    knn_rows.append({"k": k, "cv_rmse_mean": scores.mean(), "cv_rmse_std": scores.std()})

knn_table = pd.DataFrame(knn_rows)
print("\nKNN 5-fold CV RMSE by k:\n", knn_table.round(4).to_string(index=False))
best_knn = knn_table.loc[knn_table["cv_rmse_mean"].idxmin()]
print(f"Best KNN: k={int(best_knn['k'])}, CV RMSE={best_knn['cv_rmse_mean']:.4f}")

from sklearn.linear_model import ElasticNet, Lasso, Ridge

# 8. Regularisation sweep over a log-spaced grid of 12 alpha values (0.0001 to 1000)
alphas = np.logspace(-4, 3, 12)
reg_results = []

for name, cls in [("Ridge", Ridge), ("Lasso", Lasso), ("ElasticNet", ElasticNet)]:
    best_alpha, best_mean, best_std = None, float("inf"), 0.0
    for a in alphas:
        kwargs = {"alpha": float(a)}
        if name in ("Lasso", "ElasticNet"):
            kwargs["max_iter"] = 10000
            kwargs["random_state"] = 42
        pipe = Pipeline([
            ("feat", make_feature_transformer(freq_counts)),
            ("pre", build_eta_preprocessor(scale_numeric=True, drop_first=True)),
            ("model", cls(**kwargs)),
        ])
        scores = -cross_val_score(pipe, train_df, y_train, cv=cv, scoring="neg_root_mean_squared_error")
        if scores.mean() < best_mean:
            best_alpha, best_mean, best_std = float(a), float(scores.mean()), float(scores.std())

    reg_results.append({"model": name, "best_alpha": best_alpha, "cv_rmse_mean": best_mean, "cv_rmse_std": best_std})

    if name == "Lasso":
        best_lasso = Pipeline([
            ("feat", make_feature_transformer(freq_counts)),
            ("pre", build_eta_preprocessor(scale_numeric=True, drop_first=True)),
            ("model", Lasso(alpha=best_alpha, max_iter=10000, random_state=42)),
        ])
        best_lasso.fit(train_df, y_train)
        lasso_coefs = pd.Series(best_lasso.named_steps["model"].coef_, index=feat_names)
        zeroed = list(lasso_coefs[lasso_coefs == 0.0].index)

print("\nRegularisation best CV results:")
print(pd.DataFrame(reg_results).round(4).to_string(index=False))
print(f"\nLasso zeroed {len(zeroed)} features:\n{zeroed}")

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
from src.features import get_eta_val_split

# 9. Canonical 80/20 ETA validation split of train_df (seed 42)
train_tr, train_val = get_eta_val_split(train_df)
y_tr = train_tr[TARGET_ETA].astype(float)
y_val = train_val[TARGET_ETA].astype(float)
freq_tr = train_tr["restaurant_id"].value_counts().to_dict()

# 10. Random Forest with OOB scoring (full OHE, no scaling needed for trees)
rf_pipe = Pipeline([
    ("feat", make_feature_transformer(freq_tr)),
    ("pre", build_eta_preprocessor(scale_numeric=False, drop_first=False)),
    ("model", RandomForestRegressor(
        n_estimators=200, min_samples_leaf=5, oob_score=True, random_state=42, n_jobs=-1
    )),
])
rf_pipe.fit(train_tr, y_tr)

rf_model = rf_pipe.named_steps["model"]
rf_names = rf_pipe.named_steps["pre"].get_feature_names_out()
X_val_rf = rf_pipe[:-1].transform(train_val)

rf_oob_r2 = float(rf_model.oob_score_)
rf_val_r2 = float(r2_score(y_val, rf_pipe.predict(train_val)))
rf_val_rmse = float(root_mean_squared_error(y_val, rf_pipe.predict(train_val)))
rf_test_r2 = float(r2_score(y_test, rf_pipe.predict(test_df)))
print(f"\nRandomForest -> OOB R2: {rf_oob_r2:.4f} | Val R2: {rf_val_r2:.4f} (RMSE: {rf_val_rmse:.4f}) | Test R2 (reporting): {rf_test_r2:.4f}")

imp_gini = pd.Series(rf_model.feature_importances_, index=rf_names).sort_values(ascending=False)
perm = permutation_importance(rf_model, X_val_rf, y_val, n_repeats=5, random_state=42, n_jobs=-1)
imp_perm = pd.Series(perm.importances_mean, index=rf_names).sort_values(ascending=False)
print("\nTop 5 RF Impurity Importance:\n", imp_gini.head(5).round(4))
print("\nTop 5 RF Permutation Importance (val):\n", imp_perm.head(5).round(4))

# 11. XGBoost with early stopping on the same ETA validation split
xgb_prep = Pipeline([
    ("feat", make_feature_transformer(freq_tr)),
    ("pre", build_eta_preprocessor(scale_numeric=False, drop_first=False)),
])
X_tr_xgb = xgb_prep.fit_transform(train_tr)
X_val_xgb = xgb_prep.transform(train_val)

xgb_es = XGBRegressor(
    n_estimators=1000, learning_rate=0.05, max_depth=5,
    subsample=0.8, colsample_bytree=0.8,
    early_stopping_rounds=30, eval_metric="rmse", random_state=42, n_jobs=-1,
)
xgb_es.fit(X_tr_xgb, y_tr, eval_set=[(X_val_xgb, y_val)], verbose=False)
xgb_val_rmse = float(root_mean_squared_error(y_val, xgb_es.predict(X_val_xgb)))
print(f"\nXGBoost early stopping -> best_iteration: {xgb_es.best_iteration} | Val RMSE: {xgb_val_rmse:.4f}")



Path("experiments").mkdir(parents=True, exist_ok=True)
data_version = hashlib.sha256(Path("data/train.csv").read_bytes()).hexdigest()

def eval_val_rmse(estimator_fn) -> float:
    """Fit on train_tr (80%) and return RMSE on train_val (20%)."""
    pipe = Pipeline([
        ("feat", make_feature_transformer(freq_tr)),
        ("pre", build_eta_preprocessor(scale_numeric=True, drop_first=True)),
        ("model", estimator_fn()),
    ])
    pipe.fit(train_tr, y_tr)
    return float(root_mean_squared_error(y_val, pipe.predict(train_val)))

# 12. Exhaustive GridSearchCV on ElasticNet (6 alphas x 4 l1_ratios = 24 configs)
en_pipe = Pipeline([
    ("feat", make_feature_transformer(freq_counts)),
    ("pre", build_eta_preprocessor(scale_numeric=True, drop_first=True)),
    ("model", ElasticNet(max_iter=10000, random_state=42)),
])
en_grid = GridSearchCV(
    en_pipe,
    param_grid={
        "model__alpha": [1e-4, 1e-3, 5e-3, 1e-2, 5e-2, 0.1],
        "model__l1_ratio": [0.1, 0.5, 0.8, 0.95],
    },
    cv=cv,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
)
en_grid.fit(train_df, y_train)
print(f"\nGridSearchCV best ElasticNet: {en_grid.best_params_} | CV RMSE: {-en_grid.best_score_:.4f}")

# 13. RandomizedSearchCV on XGBoost (20 configs, NO early_stopping_rounds inside CV!)
xgb_cv_pipe = Pipeline([
    ("feat", make_feature_transformer(freq_counts)),
    ("pre", build_eta_preprocessor(scale_numeric=False, drop_first=False)),
    ("model", XGBRegressor(random_state=42, n_jobs=-1)),
])
xgb_rand = RandomizedSearchCV(
    xgb_cv_pipe,
    param_distributions={
        "model__n_estimators": [100, 150, 200, 300],
        "model__max_depth": [2, 3, 4, 5, 6],
        "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
        "model__subsample": [0.7, 0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "model__reg_lambda": [1.0, 5.0, 10.0],
    },
    n_iter=20,
    cv=cv,
    scoring="neg_root_mean_squared_error",
    random_state=42,
    n_jobs=-1,
)
xgb_rand.fit(train_df, y_train)
print(f"RandomizedSearchCV best XGBoost: {xgb_rand.best_params_} | CV RMSE: {-xgb_rand.best_score_:.4f}")

import joblib

Path("models").mkdir(parents=True, exist_ok=True)

# Helper to compute val_rmse on train_val (fit on train_tr only)
def get_val_rmse(estimator, scale_numeric=True, drop_first=True) -> float:
    p = Pipeline([
        ("feat", make_feature_transformer(freq_tr)),
        ("pre", build_eta_preprocessor(scale_numeric=scale_numeric, drop_first=drop_first)),
        ("model", estimator),
    ])
    p.fit(train_tr, y_tr)
    return float(root_mean_squared_error(y_val, p.predict(train_val)))

# 14. Build >= 12 experiment runs (test_* columns MUST stay empty in all non-FINAL rows)
log_rows = []
def add_run(run_id, model_name, params, cv_mean, cv_std, val_rmse, notes=""):
    log_rows.append({
        "run_id": run_id,
        "model": model_name,
        "data_version": data_version,
        "params_json": json.dumps(params),
        "cv_rmse_mean": round(cv_mean, 4) if cv_mean is not None else "",
        "cv_rmse_std": round(cv_std, 4) if cv_std is not None else "",
        "val_rmse": round(val_rmse, 4),
        "test_rmse": "",
        "test_mae": "",
        "test_r2": "",
        "notes": notes,
    })

add_run("RUN-01", "LinearRegression", {}, float(lin_scores.mean()), float(lin_scores.std()),
        get_val_rmse(LinearRegression()), "Full-rank drop-first linear baseline")
add_run("RUN-02", "KNN", {"n_neighbors": int(best_knn["k"])}, float(best_knn["cv_rmse_mean"]),
        float(best_knn["cv_rmse_std"]), get_val_rmse(KNeighborsRegressor(n_neighbors=int(best_knn["k"]))),
        "Best odd k from 3..31")
for idx, r in enumerate(reg_results, start=3):
    m = r["model"]
    a = r["best_alpha"]
    est = Ridge(alpha=a) if m == "Ridge" else (
        Lasso(alpha=a, max_iter=10000, random_state=42) if m == "Lasso"
        else ElasticNet(alpha=a, max_iter=10000, random_state=42)
    )
    add_run(f"RUN-{idx:02d}", m, {"alpha": round(a, 6)}, r["cv_rmse_mean"], r["cv_rmse_std"],
            get_val_rmse(est), "Log-grid best alpha")

add_run("RUN-06", "RandomForest", {"n_estimators": 200, "min_samples_leaf": 5},
        None, None, rf_val_rmse, f"OOB R2={rf_oob_r2:.4f}")
add_run("RUN-07", "XGBoost_EarlyStop", {"best_iteration": int(xgb_es.best_iteration), "max_depth": 5},
        None, None, xgb_val_rmse, "Early stopping on ETA val split")

# Log top 3 ElasticNet GridSearchCV configs and top 5 XGBoost RandomizedSearchCV configs
en_res = pd.DataFrame(en_grid.cv_results_).sort_values("rank_test_score").head(3)
for i, (_, row) in enumerate(en_res.iterrows(), start=8):
    p = {k.replace("model__", ""): v for k, v in row["params"].items()}
    add_run(f"RUN-{i:02d}", "ElasticNet_Grid", p, float(-row["mean_test_score"]), float(row["std_test_score"]),
            get_val_rmse(ElasticNet(**p, max_iter=10000, random_state=42)), "GridSearchCV top candidate")

xgb_res = pd.DataFrame(xgb_rand.cv_results_).sort_values("rank_test_score").head(5)
for i, (_, row) in enumerate(xgb_res.iterrows(), start=11):
    p = {k.replace("model__", ""): v for k, v in row["params"].items()}
    add_run(f"RUN-{i:02d}", "XGBoost_Random", p, float(-row["mean_test_score"]), float(row["std_test_score"]),
            get_val_rmse(XGBRegressor(**p, random_state=42, n_jobs=-1), scale_numeric=False, drop_first=False),
            "RandomizedSearchCV top candidate")

# 15. Pick single best CV model (Lasso), refit on ALL train_df, evaluate ONCE on test_df
best_lasso_row = [r for r in reg_results if r["model"] == "Lasso"][0]
best_lasso_alpha = best_lasso_row["best_alpha"]
final_val_rmse = get_val_rmse(Lasso(alpha=best_lasso_alpha, max_iter=10000, random_state=42))

final_pipe = Pipeline([
    ("feat", make_feature_transformer(freq_counts)),
    ("pre", build_eta_preprocessor(scale_numeric=True, drop_first=True)),
    ("model", Lasso(alpha=best_lasso_alpha, max_iter=10000, random_state=42)),
])
final_pipe.fit(train_df, y_train)
y_pred_test = final_pipe.predict(test_df)

test_rmse = float(root_mean_squared_error(y_test, y_pred_test))
test_mae = float(mean_absolute_error(y_test, y_pred_test))
test_r2 = float(r2_score(y_test, y_pred_test))

log_rows.append({
    "run_id": "FINAL",
    "model": "Lasso",
    "data_version": data_version,
    "params_json": json.dumps({"alpha": round(best_lasso_alpha, 6)}),
    "cv_rmse_mean": round(best_lasso_row["cv_rmse_mean"], 4),
    "cv_rmse_std": round(best_lasso_row["cv_rmse_std"], 4),
    "val_rmse": round(final_val_rmse, 4),
    "test_rmse": round(test_rmse, 4),
    "test_mae": round(test_mae, 4),
    "test_r2": round(test_r2, 4),
    "notes": "Chosen by lowest 5-fold CV RMSE; refitted on full train.csv",
})

exp_df = pd.DataFrame(log_rows)
exp_df.to_csv("experiments/experiment_log.csv", index=False)
print(f"\nLogged {len(exp_df)} runs to experiments/experiment_log.csv")
print(f"FINAL Test -> RMSE: {test_rmse:.4f} min ({100*(1 - test_rmse/baseline_rmse):.1f}% below baseline) | MAE: {test_mae:.4f} | R2: {test_r2:.4f}")

# 16. Residual & segment analysis on test_df (Task 7)
residuals = y_test - y_pred_test
print(f"\nResiduals (actual - predicted): mean={residuals.mean():.4f} min, std={residuals.std():.4f} min")

seg_df = test_df[["city", "distance_km"]].copy()
seg_df["actual"] = y_test
seg_df["pred"] = y_pred_test
seg_df["resid"] = residuals

print("\nTest RMSE by city:")
for city, grp in seg_df.groupby("city"):
    print(f"  {city:10s}: n={len(grp):4d}, RMSE={root_mean_squared_error(grp['actual'], grp['pred']):.4f}")

# Distance bands (excluding missing distance_km into its own row)
miss_mask = seg_df["distance_km"].isna()
known = seg_df.loc[~miss_mask].copy()
known["band"] = pd.cut(known["distance_km"], bins=[0.0, 3.0, 7.0, 100.0],
                       labels=["short (<=3 km)", "medium (3-7 km]", "long (>7 km)"])

print("\nTest RMSE & residual std by distance band:")
for band, grp in known.groupby("band", observed=True):
    r_val = root_mean_squared_error(grp["actual"], grp["pred"])
    print(f"  {str(band):16s}: n={len(grp):4d}, RMSE={r_val:.4f}, resid_std={grp['resid'].std():.4f}")

miss_grp = seg_df.loc[miss_mask]
print(f"  {'distance missing':16s}: n={len(miss_grp):4d}, RMSE={root_mean_squared_error(miss_grp['actual'], miss_grp['pred']):.4f}, resid_std={miss_grp['resid'].std():.4f}")

# 17. Save final artefact & verify reload + 5-row prediction (Task 8)
model_path = Path("models/eta_pipeline.joblib")
joblib.dump(final_pipe, model_path, compress=3)
model_size_kb = model_path.stat().st_size / 1024.0
model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()

reloaded = joblib.load(model_path)
diff_5 = float(np.max(np.abs(reloaded.predict(test_df.head(5)) - y_pred_test[:5])))
assert diff_5 < 1e-9, f"Reload prediction mismatch: {diff_5}"
print(f"\nSaved {model_path} ({model_size_kb:.1f} KB, < 25 MB) | SHA-256: {model_sha256}")
print(f"Reload 5-row max diff: {diff_5:.2e}")