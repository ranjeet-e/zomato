# Zomato Order Intelligence Platform

End-to-end, reproducible ML engineering system built across Parts A–E: data auditing and splitting, delivery-time (ETA) regression, cancellation-risk classification (with cost tuning and a PyTorch neural challenger), customer segmentation/anomaly detection/collaborative filtering, a guardrailed RAG support assistant, and FastAPI serving with MLOps gates, monitoring, drift checks, and responsible-AI documentation.

## Free-Path Choices & Environment
- **OS / Python:** macOS Apple Silicon (`arm64`, CPU) with Homebrew `libomp`, Python **`3.11.16`**, and pinned dependencies in `requirements.txt` (with CPU PyTorch index).
- **LLM (Parts D & E):** Local open-source **`Qwen/Qwen2.5-0.5B-Instruct`** on CPU (with deterministic token-overlap fallback inside `judge_answer` when the 0.5B model emits truncated JSON).
- **Embeddings & Re-ranker (Part D):** Local **`sentence-transformers/all-MiniLM-L6-v2`** (`384`-d unit vectors), local **`ChromaDB`** cosine store (`chroma_store/`), **`rank-bm25`** (`[a-z0-9]+` tokeniser), and local **`cross-encoder/ms-marco-MiniLM-L-6-v2`**.
- **Serving & Containerisation (Part E):** `Dockerfile`, `.dockerignore`, and pinned `requirements.txt` are included; because Docker Engine is not installed on this Mac, the FastAPI service was executed and verified locally with **`uvicorn`**.

## Repository Layout
```text
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
data/        generate_data.py, 8 generated data files, train/test & imputed CSVs, oos_questions.json
src/         cleaning.py, features.py
scripts/     partA_clean_and_audit.py, partB_eta.py, partB_cancel.py, partB_neural.py,
             partC_intelligence.py, partD_build_index.py, partD_eval.py
reports/     partA_data_audit.md, partB_eta_model.md, partB_cancel_risk.md,
             partB_neural_challenger.md, partC_customer_intelligence.md,
             partD_support_assistant.md, partE_serving_and_responsible_ai.md
experiments/ experiment_log.csv
models/      eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json, cancel_mlp.pt
prompts/     triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt
app/         main.py (FastAPI), assistant.py
guardrails/  input_guard.py, output_guard.py
mlops/       pipeline_gates.py, monitoring.py, drift.py
tests/       api_checks.py
docs/        verification_log.md, model_card_eta.md, model_card_cancel_risk.md, decisions.md
logs/        predictions.jsonl (gitignored; written at runtime)
chroma_store/ persisted ChromaDB collection (gitignored; rebuilt by scripts/partD_build_index.py)
```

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
- `data/oos_questions.json`: 8 out-of-scope questions (4 near-domain, 4 far-domain) for Part D threshold calibration.

## Reproduction Commands (from repository root)
Run every script in order from the repository root with `PYTHONPATH=.` after activating `.venv`:

1. `python data/generate_data.py` → `orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400`
2. `PYTHONPATH=. python scripts/partA_clean_and_audit.py` → `Cleaned row count: 11960` | `Pandas vs NumPy max absolute difference: 1.07e-13`
3. `PYTHONPATH=. python scripts/partB_eta.py` → `FINAL Test -> RMSE: 4.8892 min (66.9% below baseline) | MAE: 3.5222 | R2: 0.8901`
4. `PYTHONPATH=. python scripts/partB_cancel.py` → `Test @ 0.12 (Chosen threshold) -> Cost: INR 5173.49/1k | Recall: 0.5605 | Precision: 0.2438`
5. `PYTHONPATH=. python scripts/partB_neural.py` → `Stage 2 (LR default) 0.3441 PR-AUC vs Stage 3 (PyTorch MLP) 0.2542 PR-AUC`
6. `PYTHONPATH=. python scripts/partC_intelligence.py` → `K=3 (Dunn=0.3342) | Z-score F1=1.0000 | Test Item-CF RMSE: 1.0055`
7. `PYTHONPATH=. python scripts/partD_build_index.py` → `ChromaDB collection 'help_center' count: 18`
8. `PYTHONPATH=. python scripts/partD_eval.py` → `Triage zero-shot 0.5800 -> few-shot 0.7800 | Rerank MRR: 0.8631 | Threshold 0.30 (0.9167)`
9. `PYTHONPATH=. python mlops/pipeline_gates.py` → `PASS [data-quality] / PASS [model] / PASS [output]` (exit `0`; `--corrupt-constant` exits `1`)
10. `PYTHONPATH=. python mlops/drift.py` → `Unshifted max PSI: 0.0031 (no drift) | Shifted: distance_km PSI=4.8945, weather PSI=0.2326 (significant drift)`
11. `PYTHONPATH=. python tests/api_checks.py` → `API checks passed: all 200s, 422s, 5-row offline parity (<1e-9), build_features embedded, injection refused!`

## Running the API (New Engineer Quickstart)
```zsh
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
PYTHONPATH=. .venv/bin/python scripts/partD_build_index.py
PYTHONPATH=. .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Test endpoints:
```zsh
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/info
```
