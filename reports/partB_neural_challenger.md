# Part B Stage 3 — PyTorch Neural-Network Challenger

## 1. Architecture & Parameter Count
Built `CancelMLP(nn.Module)` on the exact same Stage 2 preprocessed dense features (`39` inputs, fitted on `train_tr` only from the 80/20 stratified validation split of `train.csv`, seed `42`):
- **Layers:** `Linear(39 -> 64) -> BatchNorm1d(64) -> ReLU -> Linear(64 -> 32) -> BatchNorm1d(32) -> ReLU -> Linear(32 -> 1)` (no BatchNorm or ReLU after the output layer; all linear weights use He/Kaiming initialisation with zero bias).
- **Parameter Count Check:**
  - By formula: `(39*64 + 64) + (2*64) + (64*32 + 32) + (2*32) + (32*1 + 1) = 2560 + 128 + 2080 + 64 + 33 = 4,865`
  - By `sum(p.numel() for p in model.parameters())`: **`4,865`** (exact match).

---

## 2. Training Setup & Epoch Log
- **Loss & Optimiser:** `BCEWithLogitsLoss(pos_weight=14.28)` to handle the rare `6.5%` positive class, trained with `Adam(lr=1e-3)` and `DataLoader(batch_size=256, shuffle=True)`.
- **Loop & Validation:** Every batch runs the 5 steps (`zero_grad`, forward pass, loss, `backward`, `step`), and validation runs under `torch.no_grad()`.
- **Scheduler & Early Stopping:** `ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` monitoring validation PR-AUC, early stopping with `patience=8`, cap `60` epochs.

| Epoch | Train Loss | Val PR-AUC | Learning Rate |
| --- | --- | --- | --- |
| 1 | 1.3765 | 0.1515 | 0.0010 |
| 2 | 1.1634 | 0.2051 | 0.0010 |
| 3 | 1.0867 | 0.2299 | 0.0010 |
| 4 | 1.0465 | 0.2434 | 0.0010 |
| 5 | 1.0112 | 0.2558 | 0.0010 |
| 6 | 0.9838 | 0.2727 | 0.0010 |
| 7 | 0.9597 | 0.2757 | 0.0010 |
| 8 | 0.9393 | 0.2811 | 0.0010 |
| 9 | 0.9218 | 0.2824 | 0.0010 |
| 10 | 0.9002 | 0.2813 | 0.0010 |
| 11 | 0.8920 | 0.2844 | 0.0010 |
| 12 | 0.8765 | 0.2829 | 0.0010 |
| **13** | **0.8599** | **0.2874** | **0.0010** |
| 14 | 0.8425 | 0.2809 | 0.0010 |
| 15 | 0.8306 | 0.2838 | 0.0010 |
| 16 | 0.8158 | 0.2770 | 0.0010 |
| 17 | 0.8064 | 0.2814 | 0.0010 |
| 18 | 0.7842 | 0.2774 | **0.0005** |
| 19 | 0.7847 | 0.2790 | 0.0005 |
| 20 | 0.7675 | 0.2777 | 0.0005 |
| 21 | 0.7602 | 0.2723 | 0.0005 |

- **Early stopping triggered:** Epoch `21` (best weights restored from Epoch **`13`**, best `val_pr_auc = 0.2874`; scheduler halved LR at Epoch `18` after stalling).
- **Checkpoint Reload Check:** Saved `models/cancel_mlp.pt` (`25.3 KB`), reloaded into a fresh `CancelMLP(39)`, and verified validation logits matched to **`0.00e+00`** (`< 1e-6`).

---

## 3. Test Comparison vs Stage 2 (`test.csv`, `n = 2392`)
Each model's threshold was chosen by minimizing expected cost (`120 * FN + 15 * FP`) without touching `test.csv` (`0.12` from training OOF for Stage 2; `0.63` from `train_val` for the MLP).

| Model | Threshold | Test PR-AUC | Recall | Precision | Cost (INR / 1,000 orders) |
| --- | --- | --- | --- | --- | --- |
| **Stage 2 (`LR default`)** | **0.12** | **0.3441** | **0.5605** | **0.2438** | **5,173.50** |
| Stage 3 (`PyTorch MLP`) | 0.63 | 0.2542 | 0.5223 | 0.2181 | 5,606.19 |

### Recommendation (`<= 150` words)
We should keep serving **Stage 2's Logistic Regression (`models/cancel_pipeline.joblib` at threshold `0.12`)** and reject the PyTorch MLP challenger. On the exact same unseen test orders, Logistic Regression achieves a much stronger **PR-AUC (`0.3441` vs `0.2542`)**, catches more cancellations (**recall `56.05%` vs `52.23%`**) with fewer false alarms (**precision `24.38%` vs `21.81%`**), and lowers operating cost by **INR 432.69 per 1,000 orders** (`5,173.50` vs `5,606.19`). Because cancellation risk here follows smooth additive log-odds on ~7,650 rows, a 4,865-parameter neural network overfits tabular noise instead of improving rankings. Logistic Regression is also directly interpretable via feature weights, weighs only `3.9 KB` in one self-contained scikit-learn pipeline, and avoids PyTorch serving overhead.