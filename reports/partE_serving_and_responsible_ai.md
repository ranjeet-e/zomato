# Part E — Serving, MLOps & Responsible AI

## 1. FastAPI Service & Training-Serving Parity (`app/main.py`, `tests/api_checks.py`)
- Built FastAPI endpoints `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, and `POST /support/ask` with strict Pydantic validation (`items >= 1`, `weather` restricted to `clear`, `rain`, `heavy_rain`, positive `distance_km`, `prep_time_min`, `order_value_inr`).
- Both `models/eta_pipeline.joblib` and `models/cancel_pipeline.joblib` embed `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})` as their first step, eliminating training-serving skew.
- `tests/api_checks.py` verified `200` on valid payloads, `422` on invalid payloads (`items=0`, `weather="storm"`), `< 1e-9` parity with offline pipelines across 5 non-missing rows of `data/test.csv`, and prompt-injection refusal on `/support/ask`.

---

## 2. Packaging & Release Gates (`Dockerfile`, `requirements.txt`, `mlops/pipeline_gates.py`)
- Pinned all 20 packages in `requirements.txt` with `--extra-index-url` for CPU PyTorch wheels at the top, plus `.dockerignore` and a multi-layer cached `python:3.11-slim` `Dockerfile` running Uvicorn on `0.0.0.0:8000`. Because Docker Engine is unavailable on this Mac, local Uvicorn serving (`{"status":"ok"}`) was verified and recorded in `docs/verification_log.md`.
- Implemented 3 release gates in `mlops/pipeline_gates.py` (passing run `exit 0`; constant-column corruption test `--corrupt-constant` failed data-quality gate at column `[5]` with `exit 1`).
- **Why the 5% minority-share threshold is configurable and relaxed for rare events:** A fraud, churn, or rare-event dataset often has a genuine positive base rate of `1%–3%`, so hard-coding a `5%` floor would permanently block valid deployments unless tuned via `--min-minority-share` to match each problem's true prevalence.

---

## 3. Structured Logging & Monitoring (`mlops/monitoring.py`, `logs/predictions.jsonl`)
- Simulated 200+ requests (`214` logged predictions, `2` validation errors, `cancel_flag_rate_last_100 = 0.21`), writing only `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms` (never raw request bodies, PII, or API keys).
- **Observed Latency:** **`P50 = 8.175 ms`**, **`P95 = 16.437 ms`**, **`P99 = 24.298 ms`**.
- **Why P99 matters more than the average:** Average latency hides tail spikes caused by cold caches or garbage collection, whereas P99 tells you the worst delay experienced by the slowest 1% of customers (which on thousands of hourly orders affects dozens of live checkouts every hour).

---

## 4. Drift Detection (`mlops/drift.py`)
Compared `data/train.csv` (`n = 9,568`, `193` missing weather) against (a) `data/test.csv` (`n = 2,392`, `46` missing weather) and (b) a shifted `test.csv` (`distance_km + 4`, plus `414` randomly relabelled non-heavy-rain rows with seed `42` so `heavy_rain` reaches `598/2,392 = 25%`).

### Drift Table (a): `train.csv` vs. Unshifted `test.csv`
| Feature | Bins | KS Stat | KS `p`-value | PSI | Status |
| --- | --- | --- | --- | --- | --- |
| `items` | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| `order_value_inr` | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| `distance_km` | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| `prep_time_min` | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| `rider_load` | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| `promo_used` | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| `weather` (4-cat incl. missing) | 4 | — | — | 0.0007 | no drift |

### Drift Table (b): `train.csv` vs. Shifted `test.csv`
| Feature | Bins | KS Stat | KS `p`-value | PSI | Status |
| --- | --- | --- | --- | --- | --- |
| `items` | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| `order_value_inr` | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| `distance_km` | 10 | 0.6178 | 0.0000 | **4.8945** | **significant drift** |
| `prep_time_min` | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| `rider_load` | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| `promo_used` | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| `weather` (4-cat incl. missing) | 4 | — | — | **0.2326** | **significant drift** |

- *(Note: `prep_time_min` and `rider_load` are both kept in our model features and monitored here; `promo_used` collapses to 1 bin after deduplicating quantile edges so its PSI is `0.0000` by definition.)*
- **Retraining rule (2 sentences):** If any core input exceeds `PSI > 0.2` with `KS p < 0.01` over two consecutive weekly windows (or if rolling MAE/PR-AUC drops `> 10%` against fresh labelled outcomes), we trigger automated shadow retraining on the latest 90 days of orders. The newly trained pipeline must clear all release gates in `mlops/pipeline_gates.py` and outperform the live model on the recent holdout window before replacing the production artefact.

---

## 5. Responsible AI

### (i) Fairness Across the Five Cities (`test.csv` at threshold `0.12`)
| City | Orders (`n`) | Positives | Selection Rate | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.1602 | 0.4545 | 0.1402 | 0.1807 |
| Delhi | 450 | 25 | 0.1222 | 0.5200 | 0.0988 | 0.2364 |
| Hyderabad | 426 | 29 | 0.1479 | 0.7241 | 0.1058 | 0.3333 |
| Mumbai | 525 | 29 | 0.1848 | 0.6552 | 0.1573 | 0.1959 |
| Pune | 473 | 41 | 0.1332 | 0.4878 | 0.0995 | 0.3175 |

- **Demographic parity difference:** `0.1848 - 0.1222 =` **`0.0625`**
- **Equal-opportunity (TPR) difference:** `0.7241 - 0.4545 =` **`0.2696`**
- **Selection ratio (`min / max`):** `0.1222 / 0.1848 =` **`0.6615`** (**flagged: below `0.80`**)
- **Honest interpretation & mitigation:** With only `25–41` cancelled orders per city, a variance of just 3–4 orders shifts city TPR by `10–15` points; at the same time, keeping `city` one-hot weights caused Mumbai (`18.5%`) to be flagged noticeably more often than Delhi (`12.2%`), pushing the selection ratio below `0.80`. Dropping `city` from the cancellation classifier (or calibrating separate per-city thresholds) would pull the selection ratio back above `0.80`, at the trade-off of slightly higher global false-negative cost or extra threshold-maintenance complexity.

### (ii) Privacy Classification of All Data Files & Logging Decision
| File | Column / Key | Classification | Notes |
| --- | --- | --- | --- |
| `orders.csv` | `order_id`, `customer_id` | Direct identifier | Unique order/account keys; excluded from model features and logs. |
| `orders.csv` | `restaurant_id`, `order_ts`, `city` | Quasi-identifier | Combination of merchant, timestamp, and city can narrow identity. |
| `orders.csv` | `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `weather`, `payment_mode`, `promo_used`, `delivery_time_min`, `cancelled`, `refund_issued` | Non-identifying | Operational / order attributes without direct user identity. |
| `restaurants.csv` | `restaurant_id` | Direct identifier | Merchant identifier. |
| `restaurants.csv` | `cuisine`, `rating`, `avg_prep_min`, `price_tier` | Non-identifying | Restaurant attributes. |
| `customers.csv` | `customer_id` | Direct identifier | Account identifier. |
| `customers.csv` | `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` | Quasi-identifier | Behavioural fingerprint (`city` + frequency + spend) can re-identify rare users. |
| `interactions.csv` | `user_id` | Direct identifier | Panel user identifier. |
| `interactions.csv` | `restaurant_id` | Quasi-identifier | Links ratings to a specific restaurant. |
| `interactions.csv` | `rating` | Non-identifying | Integer score `1–5`. |
| `tickets.csv` | `ticket_id` | Direct identifier | Support ticket identifier. |
| `tickets.csv` | `text` | Quasi-identifier | Free text may mention order/contact details. |
| `tickets.csv` | `category` | Non-identifying | Six fixed label names. |
| `anomaly_truth.csv` | `order_id` | Direct identifier | Points directly to an order row. |
| `help_center.json` | `doc_id`, `text` | Non-identifying | Public policy corpus. |
| `golden_set.json` | `question`, `expected_doc_id` | Non-identifying | Benchmark QA pairs. |

- **Pseudonymisation vs. anonymisation:** Pseudonymisation replaces direct identifiers with a reversible token or keyed hash so records can still be re-linked with the key, whereas anonymisation irreversibly removes or aggregates identifying fields so an individual can never be re-identified.
- **Prediction-log decision:** Our `logs/predictions.jsonl` stores **no identifiers at all** (neither `order_id`, `customer_id`, nor raw request bodies—only timestamp, model version, endpoint, prediction, confidence, and latency), because model latency and score drift monitoring do not require user-level linkage.

### (iii) Documentation
- Model cards: [`docs/model_card_eta.md`](../docs/model_card_eta.md) and [`docs/model_card_cancel_risk.md`](../docs/model_card_cancel_risk.md).
- Architecture Decision Records & Risk Register: [`docs/decisions.md`](../docs/decisions.md).

### (iv) Human Oversight Policy (`test.csv`, `n = 2,392`, scaled per `1,000` orders)
| Risk Band (`p = cancel_probability`) | Action | Expected Orders / 1,000 | Cost Implication |
| --- | --- | --- | --- |
| Low (`p < 0.12`) | No action (dispatch normally) | **849.1** (`2031 / 2392`) | INR `0` intervention cost; residual missed-cancellation exposure (`~28.8 FN/1k × INR 120 = INR 3,461.5 / 1k`). |
| Medium (`0.12 <= p < 0.30`) | Proactive automated confirmation message | **114.1** (`273 / 2392`) | Minimal automated messaging cost; prevents false-alarm agent overload while catching moderate-risk orders. |
| High (`p >= 0.30`) | Human support call before rider dispatch | **36.8** (`88 / 2392`) | `36.8 × INR 15 =` **INR `551.8 / 1k`** in agent call cost, focusing human bandwidth on highest-risk orders. |
