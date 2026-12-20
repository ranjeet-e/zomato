# Model Card — Cancellation-Risk Classifier (`cancel_logreg_v1`)

## 1. Intended Use
- **Purpose:** Estimate pre-dispatch cancellation probability (`cancelled == 1`) at checkout so operations can send confirmation nudges or human calls before dispatching riders.
- **Intended Users:** Dispatch operations workflows and `/predict/cancel-risk` FastAPI endpoint (`models/cancel_pipeline.joblib` at cost-optimal threshold `0.12` in `models/cancel_threshold.json`).
- **Out-of-Scope Uses:** Never auto-cancel an order without customer confirmation, and never use to deny service or score customer creditworthiness.

## 2. Training Data
- **Dataset:** `data/train.csv` (`9,568` orders: `626` cancelled = `6.54%`, `8,942` completed = `93.46%`), using the exact same leak-free order-time feature set as ETA (`refund_issued` and `delivery_time_min` excluded).

## 3. Evaluation Metrics (`data/test.csv`, `n = 2,392`, `157` cancellations)
- **Overall (`threshold = 0.12`, cost-tuned for `FN = INR 120`, `FP = INR 15`):**
  - Test PR-AUC = **`0.3441`** (vs `0.0656` no-skill baseline)
  - Recall = **`0.5605`**, Precision = **`0.2438`**
  - Expected Operating Cost = **INR `5,173.49` per 1,000 orders** (vs INR `7,173.91` at `0.50`)
- **By City (`Selection Rate` / `TPR` / `FPR` / `Precision`):**
  - Bengaluru (`n=518, pos=33`): `0.1602` / `0.4545` / `0.1402` / `0.1807`
  - Delhi (`n=450, pos=25`): `0.1222` / `0.5200` / `0.0988` / `0.2364`
  - Hyderabad (`n=426, pos=29`): `0.1479` / `0.7241` / `0.1058` / `0.3333`
  - Mumbai (`n=525, pos=29`): `0.1848` / `0.6552` / `0.1573` / `0.1959`
  - Pune (`n=473, pos=41`): `0.1332` / `0.4878` / `0.0995` / `0.3175`

## 4. Limitations & Ethical Considerations
- **Geographic Selection Disparity:** City selection ratio is **`0.6615`** (`< 0.80`), reflecting small test positives per city (`25–41`) and slight sample differences across `city` dummies (`Mumbai` flagged `18.5%` vs `Delhi` `12.2%`).
- **False Alarms:** Roughly 3 in 4 flagged orders at `0.12` would still complete (`Precision = 24.4%`), so interventions must remain light-touch (automated message for medium risk, human call only for high risk `>= 0.30`).
