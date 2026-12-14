import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

np.random.seed(42)

# 1. Task 1: Load customers.csv and standardise the 4 behavioural features
cust_df = pd.read_csv("data/customers.csv")
seg_cols = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]

scaler_seg = StandardScaler()
X_seg = scaler_seg.fit_transform(cust_df[seg_cols])

# Precompute 1800 x 1800 pairwise Euclidean distances once for exact Dunn index
pair_dists = cdist(X_seg, X_seg, metric="euclidean")

k_rows = []
models_by_k = {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_seg)
    models_by_k[k] = (km, labels)

    # Exact Dunn index from definition: min inter-cluster dist / max intra-cluster dist
    inter_mask = labels[:, None] != labels[None, :]
    intra_mask = labels[:, None] == labels[None, :]
    min_inter = float(pair_dists[inter_mask].min())
    max_intra = float(pair_dists[intra_mask].max())
    dunn = min_inter / max_intra

    k_rows.append({
        "K": k,
        "wcss": float(km.inertia_),
        "min_inter_dist": min_inter,
        "max_intra_dist": max_intra,
        "dunn_index": dunn,
    })

k_table = pd.DataFrame(k_rows)
print("K-Means (K=2..7) on standardised customer behaviour:")
print(k_table.round(4).to_string(index=False))

from sklearn.decomposition import PCA

# 2. Task 2: Chosen K = 3 -> unscaled segment profiles + PCA on standardised features
chosen_k = 3
km3, labels3 = models_by_k[chosen_k]
cust_df["segment"] = labels3

profile_df = (
    cust_df.groupby("segment")
    .agg(
        size=("customer_id", "count"),
        monthly_orders=("monthly_orders", "mean"),
        avg_order_value_inr=("avg_order_value_inr", "mean"),
        promo_share=("promo_share", "mean"),
        late_night_share=("late_night_share", "mean"),
    )
    .reset_index()
)
print("\nChosen K=3 unscaled segment profiles:")
print(profile_df.round(3).to_string(index=False))

# Fit PCA on standardised X_seg
pca = PCA(random_state=42)
pca.fit(X_seg)
evr = pca.explained_variance_ratio_
assert abs(float(evr.sum()) - 1.0) < 1e-6, "Explained variance ratios do not sum to 1"

cum_var = np.cumsum(evr)
n_95 = int(np.searchsorted(cum_var, 0.95) + 1)
print("\nPCA explained variance ratio per component:")
for i, (v, cv) in enumerate(zip(evr, cum_var), start=1):
    print(f"  PC{i}: {v:.6f} (cumulative: {cv:.6f})")
print(f"Components needed for >=95% variance: {n_95} (sum={evr.sum():.6f})")

# Project the 3 standardised K-Means centroids into 2D PCA space (PC1, PC2)
centroids_2d = pca.transform(km3.cluster_centers_)[:, :2]
centroid_tbl = pd.DataFrame({
    "segment": range(chosen_k),
    "size": profile_df["size"].to_numpy(),
    "PC1": centroids_2d[:, 0],
    "PC2": centroids_2d[:, 1],
})
print("\n2D PCA coordinates of K=3 centroids:")
print(centroid_tbl.round(4).to_string(index=False))

from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score

# 3. Tasks 3 & 4: Anomaly detection on all cleaned orders (train + test, median-imputed)
all_orders = pd.concat(
    [pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")],
    ignore_index=True,
)
anom_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
X_anom = all_orders[anom_cols].copy()
for col in anom_cols:
    X_anom[col] = X_anom[col].fillna(X_anom[col].median())

truth_ids = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
y_anom_true = all_orders["order_id"].isin(truth_ids).astype(int).to_numpy()
print(f"\nCleaned orders: {len(all_orders)} | True anomalies present: {int(y_anom_true.sum())}")

def score_anomaly(name: str, y_pred: np.ndarray) -> dict:
    tp = int(((y_pred == 1) & (y_anom_true == 1)).sum())
    return {
        "method": name,
        "flagged": int(y_pred.sum()),
        "true_positives": tp,
        "precision": float(precision_score(y_anom_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_anom_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_anom_true, y_pred, zero_division=0)),
    }

val = X_anom["order_value_inr"].to_numpy()

# (a) Z-score rule (|z| > 3) on order_value_inr
z_scores = np.abs((val - val.mean()) / val.std(ddof=0))
pred_z = (z_scores > 3.0).astype(int)

# (b) IQR rule on order_value_inr
q1, q3 = np.percentile(val, [25, 75])
iqr = q3 - q1
pred_iqr = ((val < q1 - 1.5 * iqr) | (val > q3 + 1.5 * iqr)).astype(int)

# (c) Isolation Forest (contamination=0.01, seed=42) on 5 features
iso_01 = IsolationForest(contamination=0.01, random_state=42)
pred_iso_01 = (iso_01.fit_predict(X_anom) == -1).astype(int)

anom_table = pd.DataFrame([
    score_anomaly("Z-score (|z| > 3)", pred_z),
    score_anomaly("IQR (1.5 * IQR)", pred_iqr),
    score_anomaly("IsolationForest (0.01)", pred_iso_01),
])
print("\nAnomaly Detection Comparison (Task 3):")
print(anom_table.round(4).to_string(index=False))

# Task 4: Contamination sensitivity on Isolation Forest (0.005, 0.01, 0.02)
sens_rows = []
for c in [0.005, 0.01, 0.02]:
    iso = IsolationForest(contamination=c, random_state=42)
    p = (iso.fit_predict(X_anom) == -1).astype(int)
    sens_rows.append(score_anomaly(f"contamination={c}", p))

sens_table = pd.DataFrame(sens_rows)
print("\nIsolation Forest Contamination Sensitivity (Task 4):")
print(sens_table.round(4).to_string(index=False))
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

# 4. Task 5: Item-based collaborative filtering on data/interactions.csv
inter_df = pd.read_csv("data/interactions.csv")
n_users = inter_df["user_id"].nunique()
n_rests = inter_df["restaurant_id"].nunique()
sparsity = 1.0 - len(inter_df) / (n_users * n_rests)
print(f"\nInteractions: {len(inter_df)} rows | users={n_users}, restaurants={n_rests} | sparsity={sparsity:.4f}")

tr_inter, te_inter = train_test_split(inter_df, test_size=0.2, random_state=42)

def fit_item_cf(ratings_df: pd.DataFrame):
    """Fit user means, centred ratings, and item-item cosine similarity on ratings_df."""
    global_mean = float(ratings_df["rating"].mean())
    mat = ratings_df.pivot(index="user_id", columns="restaurant_id", values="rating")
    user_means = mat.mean(axis=1)
    centered = mat.sub(user_means, axis=0).fillna(0.0)
    sim_arr = cosine_similarity(centered.T)
    np.fill_diagonal(sim_arr, 0.0)
    sim_df = pd.DataFrame(sim_arr, index=mat.columns, columns=mat.columns)
    return global_mean, user_means, mat, centered, sim_df

def predict_rating(u: int, i: int, global_mean: float, user_means, mat, centered, sim_df) -> float:
    """Predict rating for (user u, restaurant i) using top-10 positive-similarity neighbours."""
    if u not in user_means.index:
        return global_mean
    u_mean = float(user_means.loc[u])
    if i not in sim_df.index:
        return u_mean

    u_rated = mat.loc[u].dropna().index
    sims = sim_df.loc[u_rated, i]
    pos_sims = sims[sims > 0.0]
    if len(pos_sims) == 0:
        return u_mean

    top_nbrs = sorted(pos_sims.items(), key=lambda kv: (-float(kv[1]), int(kv[0])))[:10]
    num = sum(float(s) * float(centered.loc[u, j]) for j, s in top_nbrs)
    den = sum(abs(float(s)) for _, s in top_nbrs)
    return u_mean + (num / den) if den > 0 else u_mean

# Evaluate on 20% held-out test interactions (fitted on 80% training ratings only)
g_mean, u_means, r_mat, r_cent, s_mat = fit_item_cf(tr_inter)
y_true_cf = te_inter["rating"].to_numpy(dtype=float)
pred_global = np.full(len(te_inter), g_mean)
pred_item_cf = np.array([
    predict_rating(int(r.user_id), int(r.restaurant_id), g_mean, u_means, r_mat, r_cent, s_mat)
    for r in te_inter.itertuples(index=False)
])

rmse_global = float(root_mean_squared_error(y_true_cf, pred_global))
rmse_item = float(root_mean_squared_error(y_true_cf, pred_item_cf))
print(f"Test Global-Mean RMSE: {rmse_global:.4f} | Test Item-CF RMSE: {rmse_item:.4f}")

# Refit on 100% of interactions.csv and generate Top-5 recommendations for users 1, 2, 3
g_full, u_full, mat_full, cent_full, sim_full = fit_item_cf(inter_df)
all_rest_ids = sorted(inter_df["restaurant_id"].unique())

for uid in [1, 2, 3]:
    already_rated = set(inter_df.loc[inter_df["user_id"] == uid, "restaurant_id"].astype(int))
    candidates_cf = [rid for rid in all_rest_ids if int(rid) not in already_rated]
    scored = [
        (int(rid), predict_rating(uid, int(rid), g_full, u_full, mat_full, cent_full, sim_full))
        for rid in candidates_cf
    ]
    top5 = sorted(scored, key=lambda kv: (-round(kv[1], 6), kv[0]))[:5]
    print(f"User {uid} (mean={u_full.loc[uid]:.2f}, rated={len(already_rated)}): Top 5 -> {[(rid, round(p, 4)) for rid, p in top5]}")
