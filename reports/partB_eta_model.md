# Part B Stage 1 — Delivery-Time (ETA) Regression Model

## 1. Problem Framing & Baseline
- **Goal:** Predict `delivery_time_min` (regression) at checkout so customers see an ETA they can trust.
- **Metric:** RMSE in minutes, because large late-delivery mistakes hurt customer trust more than small 1-minute misses.
- **Baseline:** Predict the training-set mean ETA for every test order.
  - Baseline Test RMSE: `14.7496` min (reporting figure only, never used to pick models).
  - Target to hit (`>= 30%` reduction): `<= 10.3247` min.
- **Final Result (`FINAL` row in `experiments/experiment_log.csv`):** Lasso (`alpha = 0.008111`) got **Test RMSE = `4.8892` min** (**66.9% lower than baseline**), **MAE = `3.5222` min**, and **$R^2 = 0.8901$**. So it easily passes the 30% goal.

---

## 2. Feature Engineering & Leakage Register
- Every model starts with `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})` inside the scikit-learn `Pipeline`, followed by `ColumnTransformer` (median/mode imputation, scaling for linear/KNN models, one-hot encoding).
- `freq_counts` only counts how many times each `restaurant_id` appears in `train.csv` (it never touches the target `delivery_time_min`), so saving it inside the pipeline is leak-free and stops serving drift.
- Linear-family models use `OneHotEncoder(drop="first", handle_unknown="ignore")` so dummy columns don't add up to 1 next to the intercept. Full-rank check on `train.csv` passed: **Rank = `40` == Columns + intercept (`40`)**.

### Leakage & Availability Register (`orders.csv` columns excluded or reviewed)
| Column | Kept or Excluded | Reason |
| --- | --- | --- |
| `order_id` | Excluded | Just a unique ID; gives no real-world signal. |
| `customer_id` | Excluded | High-cardinality ID; would just memorise customers instead of generalising. |
| `order_ts` | Excluded (raw) | Raw timestamp string replaced by `order_hour`, `order_dayofweek`, `is_weekend`, rush flags, and `hour_sin` / `hour_cos`. |
| `delivery_time_min` | Excluded | This is the target we are trying to predict. |
| `cancelled` | Excluded | Only known after the order finishes or cancels, not when quoting ETA. |
| `refund_issued` | Excluded | Post-outcome column recorded after cancellation/delivery; pure leakage. |
| `is_value_outlier` | Excluded | Derived from training IQR fences; keeping only raw order fields makes serving inputs clean. |
| `prep_time_min` | **Kept** | The kitchen's current prep-time estimate is available from restaurant queue telemetry at order time. |
| `rider_load` | **Kept** | Active orders on nearby riders are known to dispatch when the ETA is shown. |

---

## 3. Linear Regression & KNN
- **Linear Regression 5-fold CV RMSE:** `4.7697` min (`+/- 0.1454`).
- **Top 3 coefficients by absolute size** (dropped baseline categories: `clear` for weather, `Bengaluru` for city, `card` for payment, `Biryani` for cuisine, `large` for `items_bin`):
  1. `weather_heavy_rain` (`+14.0844`): compared to `clear` weather, heavy rain adds **+14.08 minutes** to delivery time.
  2. `distance_km` (`+11.3704`): since numeric features are scaled, a +1 standard deviation jump in distance adds **+11.37 minutes**.
  3. `weather_rain` (`+6.0276`): compared to `clear` weather, normal rain adds **+6.03 minutes**.

### KNN Regressor (5-fold CV across odd `k` from 3 to 31, scaled features)
| `k` | CV RMSE Mean | CV RMSE Std |
| --- | --- | --- |
| 3 | 8.5111 | 0.1934 |
| 5 | 8.1046 | 0.1938 |
| 7 | 7.9898 | 0.2284 |
| 9 | 7.9317 | 0.2325 |
| **11** | **7.9202** | **0.2498** |
| 13 | 7.9247 | 0.2593 |
| 15 | 7.9335 | 0.2499 |
| 17 | 7.9630 | 0.2641 |
| 19 | 7.9908 | 0.2651 |
| 21 | 8.0134 | 0.2640 |
| 23 | 8.0472 | 0.2667 |
| 25 | 8.0791 | 0.2691 |
| 27 | 8.1099 | 0.2695 |
| 29 | 8.1409 | 0.2570 |
| 31 | 8.1716 | 0.2610 |

- Best KNN is **`k = 11`** (`7.9202` min), which is still ~3.15 min worse than Linear Regression because Euclidean distance struggles in ~39 dimensions when many one-hot features don't affect ETA.

---

## 4. Regularisation (12-value log grid from `1e-4` to `1e3`)
| Model | Best `alpha` | CV RMSE Mean | CV RMSE Std |
| --- | --- | --- | --- |
| Ridge | 0.6579 | 4.7697 | 0.1455 |
| **Lasso** | **0.0081** | **4.7665** | **0.1473** |
| ElasticNet | 0.0004 | 4.7695 | 0.1458 |

- **Lasso zeroed out 9 features:** `items`, `order_hour`, `hour_cos`, `distance_x_load`, `city_Mumbai`, `payment_mode_wallet`, `cuisine_Pizza`, `items_bin_medium`, `items_bin_small`. (Zeroed dummies like `city_Mumbai` or `cuisine_Pizza` simply mean their ETA isn't meaningfully different from the dropped baseline categories `Bengaluru` and `Biryani`.)
- **Why Lasso zeroes features while Ridge doesn't:** Lasso uses an $L_1$ penalty (`sum(|w|)`) whose constraint shape has sharp corners on the axes, so optimization lands right on `0` for weak features. Ridge uses a smooth circular $L_2$ penalty (`sum(w^2)`), which shrinks weights close to zero without hitting exact `0`.

---

## 5. Tree Ensembles (on the 80/20 ETA Validation Split, seed 42)
- **Random Forest (`n_estimators=200, min_samples_leaf=5, oob_score=True`):**
  - Out-of-Bag $R^2$: **`0.8696`**
  - ETA Validation $R^2$: **`0.8678`** (Val RMSE: `5.2019` min)
  - Test $R^2$ (reporting only): `0.8684`
  - OOB and validation $R^2$ match closely (`0.8696` vs `0.8678`), showing the internal bootstrap check tracks unseen error well.

| Rank | Impurity Importance | Score | Permutation Importance (Val) | Score |
| --- | --- | --- | --- | --- |
| 1 | `distance_km` | 0.6405 | `distance_km` | 0.8099 |
| 2 | `prep_time_min` | 0.1445 | `prep_time_min` | 0.2156 |
| 3 | `distance_x_rain` | 0.0566 | `distance_x_rain` | 0.0860 |
| 4 | `distance_x_load` | 0.0432 | `distance_x_load` | 0.0692 |
| 5 | `is_peak_hour` | 0.0211 | `is_peak_hour` | 0.0386 |

- *Why the two methods can disagree:* Impurity importance counts training splits and tends to favour continuous or high-cardinality features, while permutation importance measures how much real validation error jumps when a column is shuffled.
- **XGBoost with Early Stopping:** Evaluated on the same 80/20 ETA validation split (`early_stopping_rounds=30`, never placed inside CV): stopped at **`best_iteration = 148`** with **Val RMSE = `4.9308` min**.

---

## 6. Tuning & Experiment Tracking
- Logged **16 runs** in [`experiments/experiment_log.csv`](experiments/experiment_log.csv) using `data_version = 00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d` (SHA-256 of `data/train.csv`). Test metrics appear only in the single `FINAL` row.
- **Exhaustive `GridSearchCV` (ElasticNet, 24 configs):** best `alpha=0.005, l1_ratio=0.95` → CV RMSE **`4.7672`** min.
- **`RandomizedSearchCV` (XGBoost, 20 configs):** best `max_depth=3, n_estimators=300, learning_rate=0.05, subsample=0.9, colsample_bytree=0.7, reg_lambda=5.0` → CV RMSE **`4.9011`** min.
- **Model Chosen:** **Lasso (`alpha = 0.008111`)** had the lowest 5-fold CV RMSE (`4.7665` min, `val_rmse = 4.7713` min) because ETA is mainly an additive linear relationship, so I refitted Lasso on all of `train.csv` and ran it once on `test.csv`.

---

## 7. Residual & Segment Analysis (`test.csv`, `n = 2392`)
- **Overall Test Residuals (`actual - predicted`):** mean = **`-0.0261` min** (almost zero bias), std = **`4.8901` min**.

### Test RMSE by City
| City | Orders (`n`) | Test RMSE (min) |
| --- | --- | --- |
| Bengaluru | 518 | 4.6052 |
| Delhi | 450 | 4.7245 |
| Hyderabad | 426 | 4.9029 |
| Mumbai | 525 | 4.7451 |
| Pune | 473 | 5.4573 |

### Test RMSE & Residual Spread by Distance Band (`distance_km` missing kept separate)
| Distance Band | Orders (`n`) | Test RMSE (min) | Residual Std (min) |
| --- | --- | --- | --- |
| Short (`<= 3 km`) | 950 | 3.5345 | 3.5343 |
| Medium (`3 - 7 km`) | 1021 | 4.1948 | 4.1947 |
| Long (`> 7 km`) | 330 | 5.5645 | 5.5671 |
| Distance missing (`NaN`) | 91 | 13.7185 | 13.7430 |

- **Does error grow with distance?** Yes — residual std widens clearly from `3.53` min (short) to `4.19` min (medium) to `5.57` min (long). Instead of showing a single exact minute, the app should show a range that gets wider on longer trips (for example `±4 min` nearby vs `±6–8 min` on `>7 km` trips).
- **In plain business terms:** On normal orders with known distance, a typical ETA estimate is off by about **3.5 minutes** (`MAE = 3.52` min overall).
- **Limitations:** First, the model is least reliable when **`distance_km` is missing** (`91` orders, RMSE **`13.72` min**) because median imputation guesses every missing trip as `3.56 km`. Second, even when distance is known, errors spread out more on long routes (`> 7 km`, RMSE `5.56` min) due to route/traffic noise.

---

## 8. Saved Artefact
- Saved final pipeline to `models/eta_pipeline.joblib` (**`3.8 KB`**, well under the 25 MB cap).
- **SHA-256:** `73d8fbdbbba981365dd46d1207a1c91557926189d6af9343f3b7a36817bce444`
- **Reload check:** Predicting 5 rows of `data/test.csv` after `joblib.load` matched offline predictions with max diff **`7.11e-15`**.
- **Security note:** Never load a `.joblib` (or `.pkl`) model file from an untrusted source, because pickle deserialization can run arbitrary code on your machine.