# Part C — Customer Segmentation, Anomaly Detection & Restaurant Recommender

## 1. Customer Segmentation (`data/customers.csv`, `n = 1800`)
Standardised the four behavioural features (`monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`) and ran K-Means (`n_init=10`, `random_state=42`) for `K = 2` to `7`, computing exact Dunn index from pairwise Euclidean distances (`min inter-cluster distance / max intra-cluster distance`).

| `K` | WCSS (Inertia) | Min Inter-Cluster Dist | Max Intra-Cluster Dist | Dunn Index |
| --- | --- | --- | --- | --- |
| 2 | 3587.0425 | 1.0276 | 5.9042 | 0.1740 |
| **3** | **900.6426** | **1.0276** | **3.0750** | **0.3342** |
| 4 | 811.7905 | 0.0333 | 3.0750 | 0.0108 |
| 5 | 741.7513 | 0.0333 | 2.4213 | 0.0138 |
| 6 | 702.1487 | 0.0682 | 2.4213 | 0.0282 |
| 7 | 667.2131 | 0.0682 | 2.4213 | 0.0282 |

- **Chosen `K = 3`:** WCSS drops sharply by `75%` from `K = 2` (`3587.04`) to `K = 3` (`900.64`) and then flattens out (clear elbow at `K = 3`). At the same time, the Dunn index peaks at **`0.3342`** at `K = 3` and collapses to `0.0108` at `K = 4` because forcing a fourth cluster splits a natural segment down the middle.

---

## 2. Segment Profiles (Unscaled Means) & PCA

### Business Profiles & Actions (`K = 3`)
| Segment | Business Name | Size | Monthly Orders | Avg Order Value (INR) | Promo Share | Late-Night Share | Recommended Marketing / Ops Action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Late-Night Big Spenders | 338 | 5.076 | 647.268 | 0.150 | 0.402 | Guarantee rider supply after 10 PM and offer priority dispatch perks instead of discounts. |
| 1 | Casual Low-Frequency Diners | 842 | 3.063 | 280.618 | 0.101 | 0.054 | Run targeted weekday meal-combo nudges to lift monthly order frequency. |
| 2 | Frequent Promo Hunters | 620 | 9.008 | 421.314 | 0.451 | 0.097 | Shift them from per-order promo codes onto a paid loyalty pass (like Gold) to protect margins. |

### PCA on Standardised Features
| Component | Explained Variance Ratio | Cumulative Variance |
| --- | --- | --- |
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

- **Sum of variance ratios:** `1.000000` (within `1e-6`).
- **Components needed for `>= 95%` variance:** **`3`** (`97.24%` cumulative).

### 2D PCA Coordinates of Cluster Centroids
| Segment | Business Name | Size | PC1 | PC2 |
| --- | --- | --- | --- | --- |
| 0 | Late-Night Big Spenders | 338 | 1.4340 | 2.2305 |
| 1 | Casual Low-Frequency Diners | 842 | -1.5106 | 0.0398 |
| 2 | Frequent Promo Hunters | 620 | 1.2697 | -1.2700 |

- **PCA limitations for these data:** PCA only builds linear combinations of the four metrics, so each principal axis blends order value, frequency, promo share, and late-night behaviour together—making PC1 and PC2 harder for a marketing team to act on than the raw unscaled segment averages. In addition, PCA maximizes overall variance rather than cluster separation and cannot capture non-linear relationships between features.

---

## 3. Anomaly Detection on Cleaned Orders (`n = 11,960`, `120` true anomalies)

### Method Comparison (against `data/anomaly_truth.csv`)
| Method | Flagged | True Positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Z-score (`\|z\| > 3` on `order_value_inr`) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR (`1.5 * IQR` on `order_value_inr`) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation Forest (`contamination=0.01`, 5 features) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

### Isolation Forest Contamination Sensitivity
| Setting | Flagged | True Positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| `contamination=0.005` | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| `contamination=0.01` | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| `contamination=0.02` | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

### Deployment Choice & Z-Score Limits (`<= 120` words)
Judging from the table, I would deploy **Z-score (`|z| > 3`)**, which scored `F1 = 1.0000` (`120/120`), ahead of Isolation Forest (`0.9750`, whose F1 drops to `0.6667` if `contamination` is mis-guessed at `0.005` or `0.02`) and IQR (`0.8696`). Normally, Z-score fails under strong right skew and masking—where extreme outliers inflate the mean and standard deviation so far that `mean + 3*std` hides moderate anomalies. Part A showed extreme skewness (`10.5778`) is present here, and those `120` anomalies do pull the mean/std up, yet Z-score still catches all `120` only because there is a huge gap between normal orders (`<= 3,000` INR) and injected anomalies (`14,000–40,000` INR).

---

## 4. Item-Based Collaborative Filtering (`data/interactions.csv`)
- **Matrix size & sparsity:** `19,694` ratings across `2,996` active users and `80` restaurants → **sparsity = `0.9178`** (`91.78%` empty).
- **80/20 Holdout Evaluation (`random_state=42`, fitted on training ratings only):**
  - **Global-Mean RMSE:** `1.1751`
  - **Item-Based CF RMSE:** **`1.0055`** (beats global mean by `0.1696`)
- **Why item-CF beats global mean even at `91.78%` sparsity:** Even though each user only rates ~`6–7` of the `80` restaurants (`8.2%` density), `2,996` users still generate ~`246` ratings per restaurant on average. That gives enough overlapping pairs to reliably detect which restaurants share the same cuisine group and transfer preference via the top-10 positive-similarity neighbours (ties broken by smaller `restaurant_id`).

### Top-5 Recommendations (Refitted on 100% of `interactions.csv`, excluding already-rated restaurants)
- **User 1** (`user mean = 2.14`, `7` rated): `71` (`2.4691`), `58` (`2.3439`), `56` (`2.2886`), `46` (`2.2824`), `6` (`2.2787`)
- **User 2** (`user mean = 3.00`, `6` rated): `42` (`4.7815`), `68` (`4.7236`), `10` (`4.6988`), `8` (`4.6801`), `59` (`4.6446`)
- **User 3** (`user mean = 2.67`, `3` rated): `1` (`4.0000`), `11` (`4.0000`), `12` (`4.0000`), `13` (`4.0000`), `14` (`4.0000`) *(all 5 tie at `4.0`, so the smaller `restaurant_id` tie-breaker picks `1, 11, 12, 13, 14`)*