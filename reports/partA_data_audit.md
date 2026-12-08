# Part A — Data Foundation and Statistical Audit

All splits, outlier fences, imputation statistics, exploratory summaries, and hypothesis tests are computed strictly from the **training set** (`data/train.csv` and `data/train_imputed.csv`, `n = 9568`) after the stratified 80/20 split (`random_state=42`); `data/test.csv` (`n = 2392`) is never used to learn any statistic.

## 1. Cleaning & Preparation Log

| step | rows | missing_cells | notes |
| --- | --- | --- | --- |
| Raw | 12400 | 1245 |  |
| 1. Deduplicate | 12000 | 1200 |  |
| 2. Standardise strings | 12000 | 1440 |  |
| 3. Correct types | 12000 | 1440 |  |
| 4. Remove impossible values | 11960 | 1437 |  |
| 5. Split & flag outliers (train / test) | 9568 / 2392 | 1148 / 289 | IQR fences [-589.00, 2059.00]; flagged 124 train, 30 test |
| 6. Train-only imputation (train / test) | 9568 / 2392 | 0 / 0 | Medians: distance=3.56, prep=18.2, rider_load=2.0; weather mode=clear |

- Post-cleaning assertions passed: 0 duplicate rows, exact 5 cities, `items >= 1`, `distance_km > 0` where present, all `order_ts` parsed inside `2026-01-01 00:00` to `2026-04-30 23:59`, numeric `order_value_inr`, and 0 missing values after imputation.

## 2. Merged Summaries & NumPy Cross-Check

Left joins on `data/restaurants.csv` (`_merge_restaurant`) and `data/customers.csv` (`_merge_customer`, dropping duplicate `city`) produced zero `left_only` rows.

### City x Weather Summary (Pandas)

| city | weather | mean_delivery_time_min | order_count | cancel_rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

### Percentage of Orders > 60 min by City (Pandas)

| city | pct_above_60_min |
| --- | --- |
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

### 5 x 3 Mean Delivery Time Matrix (NumPy)

| city | clear | rain | heavy_rain |
| --- | --- | --- | --- |
| Bengaluru | 51.6830 | 57.9879 | 65.6164 |
| Delhi | 51.3877 | 57.2132 | 64.7141 |
| Hyderabad | 51.4180 | 56.6504 | 65.8387 |
| Mumbai | 51.4955 | 58.1499 | 64.6113 |
| Pune | 51.6214 | 57.2152 | 67.6938 |

- **Pandas vs NumPy max absolute difference:** `1.07e-13` (`< 1e-6` assertion passed for both the per-city >60 min table and the 5x3 matrix).

## 3. Exploratory Analysis (Training Set)

### Skewness Before & After Log Transform

| Feature | Raw Skewness | Log Skewness (ln) |
| --- | --- | --- |
| delivery_time_min | 0.7173 | -0.0892 |
| order_value_inr | 10.5778 | 0.6672 |

### Top 3 Numeric Features Correlated with `delivery_time_min`

| Feature | Pearson r with delivery_time_min |
| --- | --- |
| distance_km | 0.7975 |
| prep_time_min | 0.3759 |
| rider_load | 0.1939 |

### Data Quality Audit (4 Dimensions)

| Dimension | Concrete Defect | Affected Rows / Cells | Fixed By |
| --- | --- | --- | --- |
| Accuracy | Impossible values (items == 0 and distance_km == -1.0) | 40 rows (25 items=0, 15 distance<0) | Cleaning step 4 (remove impossible values) |
| Completeness | Missing numeric cells (distance_km, prep_time_min, rider_load) and string 'NA' in weather | 1200 numeric NaNs + 240 'NA' weather cells (1440 total after step 2) | Cleaning step 2 ('NA' -> NaN) and Task 4 train-only imputation |
| Consistency | Exact duplicate rows (400), mixed date formats, city case/spaces/'Bangalore', 'INR ' formatted values | 400 duplicates; 2400 dd/mm dates; 1438 city variants; 1200 INR strings | Cleaning steps 1 (deduplicate), 2 (city strings), and 3 (types & timestamps) |
| Timeliness | Timestamps outside [2026-01-01 00:00, 2026-04-30 23:59] or in the future | None found (0 rows) | Verified by post-cleaning timestamp bounds assertions (Task 3) |

## 4. Hypothesis Tests (`train_imputed.csv`, $\alpha = 0.05$)

### Test 1: Clear vs. Rain Delivery Time
- **Normality Check (Shapiro-Wilk, $n=500$ each, seed 42):** `clear` $W = 0.9658$ ($p = 2.1747e-09$); `rain` $W = 0.9823$ ($p = 9.2317e-06$). Both $p < 0.05$, so normality is rejected and we use the non-parametric **Mann-Whitney U test** instead of an independent two-sample t-test.
- **$H_0$:** Delivery-time distributions are identical in `clear` and `rain` weather.
- **$H_1$:** Delivery-time distributions differ between `clear` and `rain` weather.
- **Test Statistic & $p$-value:** $U = 5216525.0$, $p = 3.2699e-65$ ($\alpha = 0.05$; `clear` mean = 51.52 min, `rain` mean = 57.47 min).
- **Business Decision:** Reject $H_0$ — rain significantly increases delivery time by roughly 6 minutes on average, so ETA predictions must account for weather conditions.

### Test 2: Delivery Time Across the Five Cities
- **Method Choice:** Because Test 1 rejected normality for delivery times, we use the non-parametric **Kruskal-Wallis test** instead of one-way ANOVA.
- **$H_0$:** All five cities have the same delivery-time distribution.
- **$H_1$:** At least one city differs in delivery-time distribution.
- **Test Statistic & $p$-value:** $H = 2.9936$, $p = 0.5589$ ($\alpha = 0.05$).
- **Business Decision:** Fail to reject $H_0$ — delivery times do not differ significantly across cities, meaning operational bottlenecks are driven by order-level factors (distance, prep time, rider load, weather) rather than city-level infrastructure gaps.

### Test 3: Independence of `payment_mode` and `cancelled`
- **$H_0$:** `payment_mode` and `cancelled` are independent.
- **$H_1$:** `payment_mode` and `cancelled` are associated.
- **Test Statistic & $p$-value:** $\chi^2 = 182.2249$ (df = 3), $p = 2.9172e-39$ ($\alpha = 0.05$).

**Observed Frequencies**

| payment_mode | cancelled=0 | cancelled=1 |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

**Expected Frequencies**

| payment_mode | cancelled=0 | cancelled=1 |
| --- | --- | --- |
| card | 1810.2700 | 126.7300 |
| cod | 1701.8600 | 119.1400 |
| upi | 4577.5400 | 320.4600 |
| wallet | 852.3300 | 59.6700 |

- **Business Decision:** Reject $H_0$ — cancellation rates vary significantly by payment mode (COD orders have 247 observed cancellations vs. 119.14 expected), making payment mode a strong predictive feature.
- **Causation Caveat:** A significant chi-square association does not prove that selecting COD causes cancellations, because confounding factors such as order value, distance, or lower customer commitment on COD orders can drive both variables simultaneously.

### Test 4: 95% Confidence Interval & Error Definitions
- **95% CI for Mean `delivery_time_min`:** $\bar{x} \pm 1.96 \cdot \frac{s}{\sqrt{n}} = 53.9166 \pm 1.96 \cdot \frac{14.5575}{\sqrt{9568}} = [53.6249,\ 54.2083]$ minutes.
- **Interpretation:** Under repeated random sampling from the same order-generating process, 95% of intervals constructed in this way will contain the true population mean delivery time.
- **Type I Error (Test 1):** Concluding that `rain` and `clear` delivery times differ when they actually do not, leading the platform to pad clear/rain ETAs unnecessarily.
- **Type II Error (Test 1):** Failing to detect a real rain slowdown when one exists, causing systematically optimistic ETAs and late-delivery customer complaints during rain.
