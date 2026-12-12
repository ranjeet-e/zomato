# Zomato Order Intelligence Platform

End-to-end ML system covering data auditing, delivery-time (ETA) regression, cancellation-risk classification (with a PyTorch neural challenger), customer intelligence, a RAG support assistant with guardrails, and FastAPI serving with MLOps monitoring.

## Environment & Stack
- **OS / Hardware:** macOS (Apple Silicon `arm64`, CPU) with Homebrew `libomp`
- **Python:** `3.11.16` (`.venv`)
- **Core Libraries:** `numpy 2.4.6`, `pandas 3.1.2`, `scipy 1.17.1`, `scikit-learn 1.9.1`, `imbalanced-learn 0.14.2`, `xgboost 3.2.0`, `shap 0.51.0`, `joblib 1.6.0`

## Data Dictionary

### `data/orders.csv` (raw, deliberately dirty — 12,400 rows; 11,960 after cleaning)
| Column | Meaning |
| --- | --- |
| `order_id` | Unique order identifier |
| `customer_id` | Joins to `customers.csv` |
| `restaurant_id` | Joins to `restaurants.csv` |
| `order_ts` | Order timestamp stored as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`) |
| `city` | Delivery city (`Bengaluru`, `Mumbai`, `Delhi`, `Hyderabad`, `Pune`), raw file includes case/whitespace noise and `"Bangalore"` |
| `items` | Number of items in the basket (raw includes 25 impossible `0` rows) |
| `order_value_inr` | Basket value in INR (some rows stored as text like `"INR 1,240"`) |
| `distance_km` | Restaurant-to-customer distance in km (raw includes `NaN` and 15 impossible `-1.0` rows) |
| `prep_time_min` | Kitchen preparation time in minutes (includes `NaN`) |
| `rider_load` | Orders already assigned to the rider (includes `NaN`) |
| `weather` | Weather condition (`clear`, `rain`, `heavy_rain`, or raw text `"NA"`) |
| `payment_mode` | Payment method (`upi`, `card`, `cod`, `wallet`) |
| `promo_used` | Binary flag (`0`/`1`) indicating promo code usage |
| `delivery_time_min` | Actual delivery duration in minutes (Part B Stage 1 target) |
| `cancelled` | Binary order cancellation indicator (`0`/`1`, Part B Stage 2 target) |
| `refund_issued` | Binary post-outcome refund indicator (`0`/`1`, leaky at order time) |

### Other Data Files
- `data/restaurants.csv`: 240 restaurants with `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, and `price_tier` (1–3).
- `data/customers.csv`: 1,800 customers with `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share` (3 latent segments).
- `data/interactions.csv`: 19,694 user-restaurant ratings (`1`–`5`) across a separate panel (`user_id` is not `customers.csv`'s `customer_id`).
- `data/tickets.csv`: 600 customer support tickets labelled across 6 categories (`delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`).
- `data/help_center.json`: 18 support policy documents (`doc_id`, `text`).
- `data/golden_set.json`: 16 evaluation questions paired with `expected_doc_id`.
- `data/anomaly_truth.csv`: `order_id` list of the 120 injected abnormal baskets (25–39 items, INR 14,000–40,000) used only to score Part C anomaly detectors.

## Reproduction Commands (from repository root)
1. `python data/generate_data.py` → `orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400`
2. `PYTHONPATH=. python scripts/partA_clean_and_audit.py` → `Cleaned row count: 11960` | `Pandas vs NumPy max absolute difference: 1.07e-13`