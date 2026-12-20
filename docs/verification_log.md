# Verification Log — Part E

## 1. API & Offline Parity + Monitoring Latency (`tests/api_checks.py`)

Command:
```text
PYTHONPATH=. .venv/bin/python tests/api_checks.py
```

Output:
```text
API checks passed: all 200s, 422s, 5-row offline parity (<1e-9), build_features embedded, injection refused!
Monitoring summary after 200+ requests: {
  "total_predictions": 214,
  "total_errors": 2,
  "cancel_flag_rate_last_100": 0.21,
  "latency_p50_ms": 8.175,
  "latency_p95_ms": 16.437,
  "latency_p99_ms": 24.298
}

Total JSONL lines written to logs/predictions.jsonl: 214
Sample 20 log lines:
  {"timestamp": "2026-12-20T11:41:29.806145+00:00", "model_version": "eta_lasso_v1", "endpoint": "/predict/eta", "prediction": 54.938736, "confidence": 0.8901, "latency_ms": 6.985}
  {"timestamp": "2026-12-20T11:41:29.816515+00:00", "model_version": "cancel_logreg_v1", "endpoint": "/predict/cancel-risk", "prediction": 0.018788, "confidence": 0.981212, "latency_ms": 9.005}
  {"timestamp": "2026-12-20T11:41:29.825148+00:00", "model_version": "eta_lasso_v1", "endpoint": "/predict/eta", "prediction": 45.583495, "confidence": 0.8901, "latency_ms": 7.172}
  {"timestamp": "2026-12-20T11:41:29.834112+00:00", "model_version": "cancel_logreg_v1", "endpoint": "/predict/cancel-risk", "prediction": 0.146793, "confidence": 0.853207, "latency_ms": 7.644}
  {"timestamp": "2026-12-20T11:41:29.842666+00:00", "model_version": "eta_lasso_v1", "endpoint": "/predict/eta", "prediction": 45.95461, "confidence": 0.8901, "latency_ms": 7.223}
  {"timestamp": "2026-12-20T11:41:29.850948+00:00", "model_version": "cancel_logreg_v1", "endpoint": "/predict/cancel-risk", "prediction": 0.044136, "confidence": 0.955864, "latency_ms": 6.932}
  {"timestamp": "2026-12-20T11:41:29.859869+00:00", "model_version": "eta_lasso_v1", "endpoint": "/predict/eta", "prediction": 58.955451, "confidence": 0.8901, "latency_ms": 7.553}
  {"timestamp": "2026-12-20T11:41:29.871182+00:00", "model_version": "cancel_logreg_v1", "endpoint": "/predict/cancel-risk", "prediction": 0.168176, "confidence": 0.831824, "latency_ms": 10.084}
  {"timestamp": "2026-12-20T11:41:29.881860+00:00", "model_version": "eta_lasso_v1", "endpoint": "/predict/eta", "prediction": 74.884375, "confidence": 0.8901, "latency_ms": 9.104}
  {"timestamp": "2026-12-20T11:41:29.890415+00:00", "model_version": "cancel_logreg_v1", "endpoint": "/predict/cancel-risk", "prediction": 0.073794, "confidence": 0.926206, "latency_ms": 7.169}
  {"timestamp": "2026-12-20T11:41:29.899759+00:00", "model_version": "eta_lasso_v1", "endpoint": "/predict/eta", "prediction": 44.141759, "confidence": 0.8901, "latency_ms": 8.109}
  {"timestamp": "2026-12-20T11:41:29.909208+00:00", "model_version": "cancel_logreg_v1", "endpoint": "/predict/cancel-risk", "prediction": 0.021374, "confidence": 0.978626, "latency_ms": 7.833}
  {"timestamp": "2026-12-20T11:41:29.919278+00:00", "model_version": "eta_lasso_v1", "endpoint": "/predict/eta", "prediction": 40.298324, "confidence": 0.8901, "latency_ms": 8.34}
  {"timestamp": "2026-12-20T11:41:29.930314+00:00", "model_version": "cancel_logreg_v1", "endpoint": "/predict/cancel-risk", "prediction": 0.019952, "confidence": 0.980048, "latency_ms": 9.623}
  {"timestamp": "2026-12-20T11:41:29.941527+00:00", "model_version": "eta_lasso_v1", "endpoint": "/predict/eta", "prediction": 37.434219, "confidence": 0.8901, "latency_ms": 9.802}
  {"timestamp": "2026-12-20T11:41:29.952514+00:00", "model_version": "cancel_logreg_v1", "endpoint": "/predict/cancel-risk", "prediction": 0.008764, "confidence": 0.991236, "latency_ms": 9.633}
  {"timestamp": "2026-12-20T11:41:29.962393+00:00", "model_version": "eta_lasso_v1", "endpoint": "/predict/eta", "prediction": 54.158726, "confidence": 0.8901, "latency_ms": 8.072}
  {"timestamp": "2026-12-20T11:41:29.971004+00:00", "model_version": "cancel_logreg_v1", "endpoint": "/predict/cancel-risk", "prediction": 0.010143, "confidence": 0.989857, "latency_ms": 7.16}
  {"timestamp": "2026-12-20T11:41:29.979309+00:00", "model_version": "eta_lasso_v1", "endpoint": "/predict/eta", "prediction": 43.828857, "confidence": 0.8901, "latency_ms": 6.968}
  {"timestamp": "2026-12-20T11:41:29.987298+00:00", "model_version": "cancel_logreg_v1", "endpoint": "/predict/cancel-risk", "prediction": 0.038356, "confidence": 0.961644, "latency_ms": 6.791}
```

## 2. Container Packaging & Local Uvicorn Serving
- **Docker note:** Docker Engine / Docker Desktop is not installed on this macOS machine (`docker: command not found`), so the `docker build` / `docker run` image execution could not be performed locally. The `Dockerfile`, `.dockerignore`, and pinned `requirements.txt` (with the CPU PyTorch index) are committed in the repository, and the exact same FastAPI service was verified locally via Uvicorn:

```text
PYTHONPATH=. .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8011 &
curl -sf http://127.0.0.1:8011/health
```
Output:
```text
{"status":"ok"}
```
*(Inside a container built without `chroma_store/` or cached model weights, `/support/ask` catches the missing retrieval index and returns `"I don't have information about that. Please contact support."` with `"refused": true`.)*

## 3. Release Gates (`mlops/pipeline_gates.py`)

### Passing Run (`exit 0`)
```text
PYTHONPATH=. .venv/bin/python mlops/pipeline_gates.py
```
```text
PASS [data-quality]: 0 NaNs, 39 features, 0 constant cols, minority=0.0654 >= 0.05
PASS [model]: ETA RMSE=4.8892 (<= 10.3247), Cancel PR-AUC=0.3441 (>= 0.1313), 0 NaNs
PASS [output]: cancel labels in {0,1}, all ETA predictions > 0 (min=17.40)
Exit code: 0
```

### Deliberately Failing Run (`--corrupt-constant`, `exit 1`)
```text
PYTHONPATH=. .venv/bin/python mlops/pipeline_gates.py --corrupt-constant
```
```text
FAIL [data-quality]: constant feature column(s) detected at indices [5]
Exit code: 1
```

## 4. Drift Detection (`mlops/drift.py`)

```text
PYTHONPATH=. .venv/bin/python mlops/drift.py
```
```text
Missing weather counts -> train: 193/9568 | test: 46/2392

=== Drift Table (a): train.csv vs unshifted test.csv ===
                      feature  bins ks_stat    ks_p    psi   status
                        items     6   0.008  0.9996 0.0007 no drift
              order_value_inr    10  0.0133  0.8861 0.0017 no drift
                  distance_km    10  0.0142  0.8471 0.0031 no drift
                prep_time_min    10  0.0144  0.8324 0.0030 no drift
                   rider_load     5  0.0048     1.0 0.0009 no drift
                   promo_used     1   0.008  0.9996 0.0000 no drift
weather (4-cat incl. missing)     4       -       - 0.0007 no drift
Shifted test weather: 184/2392 -> flipped 414 rows -> 598/2392 heavy_rain

=== Drift Table (b): train.csv vs shifted test.csv ===
                      feature  bins ks_stat    ks_p    psi            status
                        items     6   0.008  0.9996 0.0007          no drift
              order_value_inr    10  0.0133  0.8861 0.0017          no drift
                  distance_km    10  0.6178     0.0 4.8945 significant drift
                prep_time_min    10  0.0144  0.8324 0.0030          no drift
                   rider_load     5  0.0048     1.0 0.0009          no drift
                   promo_used     1   0.008  0.9996 0.0000          no drift
weather (4-cat incl. missing)     4       -       - 0.2326 significant drift
```
