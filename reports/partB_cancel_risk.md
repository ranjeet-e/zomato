# Part B Stage 2 — Cancellation-Risk Classifier

## 1. Framing & Imbalance Diagnostics
- **Positive class:** `cancelled == 1`.
  - **Train (`data/train.csv`, `n = 9568`):** `8942` not cancelled (`0`), `626` cancelled (`1`, **`6.54%`**).
  - **Test (`data/test.csv`, `n = 2392`):** `2235` not cancelled (`0`), `157` cancelled (`1`, **`6.56%`**).
- **Dummy "never cancelled" test accuracy:** **`0.9344`** (`93.44%`).
- **No-skill PR-AUC (equal to positive rate):** **`0.0656`**.
- **Why accuracy and ROC-AUC mislead here:** With only `6.56%` cancellations, a useless model that always predicts `0` gets `93.44%` accuracy, and ROC-AUC stays artificially high because huge numbers of true negatives keep the false-positive rate small even when flagged orders are mostly wrong. Precision–Recall AUC (PR-AUC) ignores true negatives and focuses directly on how well we catch rare cancellations without flooding ops with false alarms.

---

## 2. Leakage Audit with Evidence
- Training a plain `LogisticRegression` once with `refund_issued` and `delivery_time_min` added gave a **Test ROC-AUC of `0.9980`**.
- Both columns are post-outcome leakage and cannot be used at order time: `refund_issued` is recorded only *after* a cancellation or delivery happens, and `delivery_time_min` is observed only *after* the food arrives.
- Removing both columns leaves the same order-time feature set from `src/features.py` (with `prep_time_min` and `rider_load` still kept because kitchen queue time and active rider load are known at checkout).

| Excluded Column | Reason Excluded at Order Time |
| --- | --- |
| `refund_issued` | Recorded after cancellation or delivery outcome (caused `0.9980` fake ROC-AUC). |
| `delivery_time_min` | Actual delivery duration; only observed after the trip ends (Stage 1 target). |
| `cancelled` | Target variable itself. |
| `order_id`, `customer_id`, `order_ts` (raw), `is_value_outlier` | IDs, raw timestamp string, and train-fence flag excluded; `prep_time_min` & `rider_load` kept as live telemetry. |

---

## 3. Logistic Regression at Default 0.5 Threshold
| Model (`threshold = 0.5`) | Confusion Matrix `[[TN, FP], [FN, TP]]` | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| LogisticRegression (default) | `[[2227, 8], [142, 15]]` | `0.6522` | `0.0955` | `0.1667` |
| LogisticRegression (`class_weight="balanced"`) | `[[1673, 562], [42, 115]]` | `0.1699` | `0.7325` | `0.2758` |

- Hand-computed precision (`TP/(TP+FP)`), recall (`TP/(TP+FN)`), and F1 (`2PR/(P+R)`) matched scikit-learn's numbers to `< 1e-9` for both models.
- **Class prediction vs probability on 5 test orders (default LR):**
  - Order 1: `actual=0`, `pred_prob=0.0177`, `pred_class=0`
  - Order 2: `actual=0`, `pred_prob=0.3110`, `pred_class=0`
  - Order 3: `actual=0`, `pred_prob=0.0052`, `pred_class=0`
  - Order 4: `actual=0`, `pred_prob=0.0039`, `pred_class=0`
  - Order 5: `actual=1`, `pred_prob=0.4951`, `pred_class=0`
- Notice Order 5 had almost a 50% cancellation chance (over 7× the base rate), yet the fixed `0.5` rule classified it as `0` (`not cancelled`).

---

## 4. Resampling & 5-Approach Stratified 5-Fold CV (`random_state=42`)
All five approaches used the exact same stratified 5-fold splits on `train.csv`. For `(c) LR + SMOTE`, `imblearn.pipeline.Pipeline` ran `SMOTE` **only inside each training fold**, so validation folds and `test.csv` were never oversampled.

| Approach | Precision | Recall | F1 | PR-AUC Mean | PR-AUC Std | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| **(a) LR default** | **0.5431** | **0.0623** | **0.1110** | **0.2904** | **0.0339** | **0.7919** |
| (c) LR + SMOTE | 0.1570 | 0.6870 | 0.2555 | 0.2818 | 0.0299 | 0.7881 |
| (b) LR balanced | 0.1559 | 0.6901 | 0.2543 | 0.2804 | 0.0310 | 0.7899 |
| (e) XGBoost weighted | 0.1703 | 0.6294 | 0.2680 | 0.2664 | 0.0286 | 0.7797 |
| (d) RF balanced | 0.2050 | 0.4968 | 0.2897 | 0.2506 | 0.0275 | 0.7734 |

- **Best model & honest near-tie check:** **`(a) LR default`** had the highest mean CV PR-AUC (`0.2904`). However, its lead over `(c) LR + SMOTE` (`0.2818`) is **`0.0086`**, which is well under one fold standard deviation (`0.0339`), so the top three linear models are in a statistical near-tie. I still pick `(a) LR default` by our stated PR-AUC rule because it keeps probabilities calibrated before cost tuning.

---

## 5. Interpretable Decision Tree, Pruning & Root Gini
| Tree Model | Train PR-AUC | Test PR-AUC | Train–Test Gap |
| --- | --- | --- | --- |
| DecisionTree (unpruned) | `1.0000` | `0.0819` | `0.9181` |
| DecisionTree (pruned: `max_depth=4, min_samples_leaf=20`) | `0.2401` | `0.2153` | `0.0248` |

- Pruning cut the train–test overfitting gap from **`0.9181` down to `0.0248`** and more than doubled Test PR-AUC (`0.0819` → `0.2153`).
- **Root Gini check:** Hand-computed $1 - (p_0^2 + p_1^2) = 1 - (0.934574^2 + 0.065426^2) = \mathbf{0.122291610}$, matching scikit-learn's `tree_.impurity[0]` (`0.122291610`).

```text
|--- distance_x_load <= 17.65
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 1095.50
|   |   |   |--- weather_heavy_rain <= 0.50 -> class: 0
|   |   |   |--- weather_heavy_rain >  0.50 -> class: 0
|   |   |--- order_value_inr >  1095.50
|   |   |   |--- weather_heavy_rain <= 0.50 -> class: 0
|   |   |   |--- weather_heavy_rain >  0.50 -> class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- log_order_value <= 6.74
|   |   |   |--- rider_load <= 4.50 -> class: 0
|   |   |   |--- rider_load >  4.50 -> class: 0
|   |   |--- log_order_value >  6.74
|   |   |   |--- rider_load <= 3.50 -> class: 0
|   |   |   |--- rider_load >  3.50 -> class: 0
|--- distance_x_load >  17.65
|   |--- payment_mode_cod <= 0.50
|   |   |--- distance_x_load <= 26.89
|   |   |   |--- order_value_inr <= 1368.00 -> class: 0
|   |   |   |--- order_value_inr >  1368.00 -> class: 0
|   |   |--- distance_x_load >  26.89
|   |   |   |--- log_order_value <= 6.77 -> class: 0
|   |   |   |--- log_order_value >  6.77 -> class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- city_Mumbai <= 0.50
|   |   |   |--- prep_time_min <= 22.90 -> class: 0
|   |   |   |--- prep_time_min >  22.90 -> class: 0
|   |   |--- city_Mumbai >  0.50
|   |   |   |--- order_value_inr <= 793.50 -> class: 0
|   |   |   |--- order_value_inr >  793.50 -> class: 1
```

---

## 6. Cost-Based Threshold Tuning (`FN = INR 120`, `FP = INR 15`)
Sweeping thresholds `0.05` to `0.95` (step `0.01`) on **training out-of-fold probabilities** of `(a) LR default` picked **`threshold = 0.12`** (OOF expected cost: **`INR 5,449.41` per 1,000 orders**). Saved in `models/cancel_threshold.json`.

| Threshold on Test (`n = 2392`) | Cost (INR / 1,000 orders) | Recall | Precision | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | --- | --- | --- | --- |
| **Chosen `0.12`** | **5,173.49** | **0.5605** | **0.2438** | `[[1962, 273], [69, 88]]` |
| Default `0.50` | 7,173.91 | 0.0955 | 0.6522 | `[[2227, 8], [142, 15]]` |

- Because missing a cancellation (`INR 120`) costs **8× more** than a confirmation call (`INR 15`), lowering the threshold to `0.12` catches 88 cancellations instead of 15 and saves **INR 2,000.42 per 1,000 orders**.

---

## 7. SHAP Explanations (XGBoost TreeExplainer)

### Global Top 5 Features by Mean `|SHAP|`
| Rank | Feature | Mean `\|SHAP\|` (log-odds) |
| --- | --- | --- |
| 1 | `distance_x_load` | `0.4201` |
| 2 | `payment_mode_cod` | `0.3925` |
| 3 | `order_value_inr` | `0.3038` |
| 4 | `promo_used` | `0.1949` |
| 5 | `distance_km` | `0.1926` |

### Three Individual Test Orders (Additivity verified: `base + sum(SHAP) == raw_margin`)
| Order | `test_idx` | Pred Prob | Actual | `base_value` | `base + sum(SHAP)` | `raw_margin` | Top 3 SHAP Contributions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Highest risk | `2315` | `0.9423` | `1` | `0.0585` | `2.7928` | `2.7928` | `distance_x_load (+0.7313)`, `weather_heavy_rain (+0.6323)`, `payment_mode_cod (+0.4736)` |
| Median risk | `2016` | `0.2947` | `0` | `0.0585` | `-0.8726` | `-0.8726` | `distance_x_load (-0.4612)`, `order_value_inr (+0.3460)`, `payment_mode_cod (-0.2924)` |
| Lowest risk | `2067` | `0.0387` | `0` | `0.0585` | `-3.2111` | `-3.2111` | `distance_x_load (-0.9117)`, `promo_used (-0.4242)`, `avg_prep_min (-0.4061)` |

- **Highest risk (`test_idx=2315`):** This cash-on-delivery order faces heavy rain and a long trip with busy riders, making cancellation very likely unless ops calls to confirm before dispatch.
- **Median risk (`test_idx=2016`):** Even though the basket value nudges risk up slightly, it is prepaid with low distance-by-rider load, keeping cancellation risk moderate.
- **Lowest risk (`test_idx=2067`):** Short trip with light rider load, a fast kitchen, and a promo code applied give the customer strong reason to wait for delivery.

---

## 8. Saved Artefacts
- `models/cancel_pipeline.joblib` (**`3.9 KB`**, `< 25 MB`, starts with `build_features` + `freq_counts`), SHA-256: `b9b92f66b63fe47b342a52e39e69becba3ec7cd88931edfaae966c47220a0c84` (reload diff on 5 test rows: `0.00e+00`).
- `models/cancel_threshold.json` (`threshold = 0.12`).
- Never load a `.joblib` file from an untrusted source due to pickle code-execution risk.