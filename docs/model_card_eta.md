# Model Card — Delivery-Time (ETA) Regression (`eta_lasso_v1`)

## 1. Intended Use
- **Purpose:** Predict expected delivery duration (`delivery_time_min`) at checkout before order placement so customers receive reliable delivery estimates.
- **Intended Users:** Checkout quote UI, dispatch monitoring, and the `/predict/eta` FastAPI endpoint (`models/eta_pipeline.joblib`).
- **Out-of-Scope Uses:** Not intended for rider wage/penalty decisions or cities outside the five trained markets (`Bengaluru`, `Mumbai`, `Delhi`, `Hyderabad`, `Pune`).

## 2. Training Data
- **Dataset:** `data/train.csv` (`9,568` cleaned orders, Jan–Apr 2026) joined with `data/restaurants.csv` (`240` restaurants).
- **Features:** `28` order-time features (`39` columns after median/mode imputation, scaling, and `OneHotEncoder(drop="first")`), embedding `build_features` and training-only `restaurant_freq` directly inside `models/eta_pipeline.joblib`.
- **Excluded Columns:** `delivery_time_min`, `cancelled`, `refund_issued`, `order_id`, `customer_id`, raw `order_ts`, `is_value_outlier`.

## 3. Evaluation Metrics (`data/test.csv`, `n = 2,392`)
- **Overall:** Test RMSE = **`4.8892` min** (`66.9%` lower than the `14.7496` min training-mean baseline), MAE = **`3.5222` min**, $R^2$ = **`0.8901`**.
- **By City (RMSE min):** Bengaluru `4.6052`, Delhi `4.7245`, Mumbai `4.7451`, Hyderabad `4.9029`, Pune `5.4573`.
- **By Distance Band:**
  - Short (`<= 3 km`, `n=950`): RMSE `3.5345`, residual std `3.5343`
  - Medium (`3–7 km`, `n=1,021`): RMSE `4.1948`, residual std `4.1947`
  - Long (`> 7 km`, `n=330`): RMSE `5.5645`, residual std `5.5671`
  - Missing `distance_km` (`n=91`): RMSE **`13.7185`**, residual std `13.7430`

## 4. Limitations & Ethical Considerations
- **Heteroscedasticity & Missing Distance:** Error spread widens with trip distance (`3.53 → 5.57` min), and missing `distance_km` produces `13.72` min RMSE under median imputation. The UI should display a distance-widening ETA window rather than an exact minute, and API validation rejects missing `distance_km`.
- **Distribution Shift:** Seasonal storms or expanded delivery radii (`mlops/drift.py` PSI > `0.2`) degrade accuracy and require retraining.
- **Deserialization Security:** `models/eta_pipeline.joblib` relies on pickle serialization and must never be loaded from untrusted sources.
