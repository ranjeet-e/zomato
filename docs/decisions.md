# Architecture Decision Records & Risk Register

## ADR-1: Serve Lasso (`alpha=0.0081`) Over Random Forest and XGBoost for ETA
- **Context:** We compared Linear Regression, KNN, Ridge, Lasso, ElasticNet, Random Forest, and tuned XGBoost via 5-fold CV on `data/train.csv`.
- **Decision:** Serve **Lasso** (`models/eta_pipeline.joblib`, `3.8 KB`), which achieved the lowest CV RMSE (`4.7665` min vs `4.9011` XGBoost and `5.2019` RF) and Test RMSE (`4.8892` min, `66.9%` below baseline).
- **Consequence:** Fast `< 10 ms` inference, minimal artefact footprint, and clear additive minute weights, with the trade-off that future non-linear traffic interactions would require revisiting tree models.

## ADR-2: Serve Calibrated Logistic Regression (`threshold = 0.12`) Over SMOTE and PyTorch MLP
- **Context:** Cancellation is rare (`6.54%`) with 8:1 asymmetric costs (`FN = INR 120`, `FP = INR 15`). We tested default LR, balanced LR, `LR + SMOTE`, RF, XGBoost, and a `4,865`-parameter PyTorch MLP.
- **Decision:** Serve **default Logistic Regression** (`models/cancel_pipeline.joblib`) at OOF cost-tuned threshold `0.12` (Test PR-AUC `0.3441`, cost `INR 5,173.49 / 1k`), rejecting the PyTorch MLP (`0.2542` PR-AUC, `INR 5,606.19 / 1k`).
- **Consequence:** Saves `INR 432.69 / 1k` over the neural challenger, removes PyTorch runtime overhead from tabular serving, and keeps predictions calibrated and explainable.

## ADR-3: Hybrid RRF + Cross-Encoder + Local Qwen2.5-0.5B with `0.30` Cosine Refusal & 2-Level Guardrails
- **Context:** Support queries combine exact policy codes (`ZPOL-GC-04`) with natural language, while local execution must stay free and prevent prompt injection or PII leaks.
- **Decision:** Index `"<doc_id>: <text>"` in ChromaDB (`all-MiniLM-L6-v2`), retrieve via RRF (`k=60`) + `ms-marco-MiniLM-L-6-v2` re-ranker (`Hit@3 = 0.8750`, `MRR = 0.8631`), refuse below `0.30` dense cosine similarity (`0.9167` combined rate), generate with `Qwen2.5-0.5B-Instruct`, and wrap with `input_guard.py` + `output_guard.py`.
- **Consequence:** Zero external API dependencies and `90%` injection recall, though the 0.5B generator can still miss paraphrased nuances and benefits from query aliases (e.g. `"delivery partner" -> "rider"`).

---

## Risk Register
| Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- |
| Weather or distance shift (monsoon / zone expansion) | Medium | High | Run `mlops/drift.py`; trigger retraining when PSI `> 0.2` and KS `p < 0.01`. |
| Geographic selection disparity (`ratio = 0.6615 < 0.80`) | Medium | Medium | Remove `city` from cancellation features or calibrate per-city thresholds. |
| Missing `distance_km` inflates ETA error (`RMSE = 13.72`) | Low (blocked by API) | High | Pydantic rejects missing/non-positive `distance_km`; release gate checks zero NaNs. |
| Small 0.5B LLM hallucinates on retrieval miss | Medium | Medium | `0.30` cosine threshold blocks low-match queries; `output_guard.py` strips PII/links. |
| Untrusted `.joblib` deserialization | Low | High | Load artefacts only from local controlled `models/` directory. |
