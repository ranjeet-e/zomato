import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.features import (
    TARGET_CANCEL,
    build_eta_preprocessor,
    make_feature_transformer,
)

# Fix all random seeds to 42 for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# 1. Load Part A splits and create an 80/20 stratified validation split of train.csv (seed 42)
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

train_tr, train_val = train_test_split(
    train_df, test_size=0.2, random_state=42, stratify=train_df[TARGET_CANCEL]
)
y_tr = train_tr[TARGET_CANCEL].to_numpy(dtype=np.float32)
y_val = train_val[TARGET_CANCEL].to_numpy(dtype=np.float32)
y_test = test_df[TARGET_CANCEL].to_numpy(dtype=np.float32)

# 2. Fit Stage 2 preprocessing on train_tr ONLY (zero validation/test leakage)
freq_tr = train_tr["restaurant_id"].value_counts().to_dict()
prep = Pipeline([
    ("feat", make_feature_transformer(freq_tr)),
    ("pre", build_eta_preprocessor(scale_numeric=True, drop_first=True)),
])
X_tr = prep.fit_transform(train_tr).astype(np.float32)
X_val = prep.transform(train_val).astype(np.float32)
X_test = prep.transform(test_df).astype(np.float32)

input_dim = X_tr.shape[1]
print(f"Features: {input_dim} | train_tr: {len(X_tr)} | train_val: {len(X_val)} | test: {len(X_test)}")


# 3. Subclass nn.Module: Input -> 64 (BN -> ReLU) -> 32 (BN -> ReLU) -> 1 (no BN, no ReLU)
class CancelMLP(nn.Module):
    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        self.relu = nn.ReLU()

        # He (Kaiming) initialisation on all linear layers
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.relu(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(-1)  # raw logits (no BN, no ReLU)


model = CancelMLP(input_dim)

# 4. Verify parameter count by formula vs sum(p.numel())
formula_params = (
    (input_dim * 64 + 64)   # fc1 weights + biases
    + (2 * 64)              # bn1 scale (gamma) + shift (beta)
    + (64 * 32 + 32)        # fc2 weights + biases
    + (2 * 32)              # bn2 scale (gamma) + shift (beta)
    + (32 * 1 + 1)          # out weights + bias
)
torch_params = sum(p.numel() for p in model.parameters())
assert formula_params == torch_params, f"Param mismatch: {formula_params} vs {torch_params}"
print(f"Parameter count -> formula: {formula_params} | PyTorch numel(): {torch_params}")

import copy
from pathlib import Path
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset

Path("models").mkdir(parents=True, exist_ok=True)

# 5. DataLoader (mini-batches of 256, shuffled for training)
train_loader = DataLoader(
    TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
    batch_size=256,
    shuffle=True,
    generator=torch.Generator().manual_seed(42),
)
X_val_t = torch.from_numpy(X_val)

# 6. Weighted BCE loss + Adam + ReduceLROnPlateau scheduler
pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=3
)

# 7. Training loop (cap 60 epochs, early stopping on val PR-AUC with patience 8)
best_val_pr = -1.0
best_epoch = 0
patience_left = 8
best_state = None
epoch_rows = []

for epoch in range(1, 61):
    model.train()
    total_loss = 0.0
    for xb, yb in train_loader:
        optimizer.zero_grad()          # 1. Zero gradients
        logits = model(xb)             # 2. Forward pass
        loss = criterion(logits, yb)   # 3. Compute loss
        loss.backward()                # 4. Backward pass
        optimizer.step()               # 5. Update weights
        total_loss += float(loss.item()) * len(xb)

    avg_loss = total_loss / len(X_tr)
    current_lr = float(optimizer.param_groups[0]["lr"])

    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_t)
        val_probs = torch.sigmoid(val_logits).numpy()
    val_pr_auc = float(average_precision_score(y_val, val_probs))

    epoch_rows.append({
        "epoch": epoch,
        "train_loss": round(avg_loss, 4),
        "val_pr_auc": round(val_pr_auc, 4),
        "lr": current_lr,
    })

    if val_pr_auc > best_val_pr:
        best_val_pr = val_pr_auc
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        patience_left = 8
    else:
        patience_left -= 1

    scheduler.step(val_pr_auc)
    if patience_left == 0:
        print(f"Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}, best val PR-AUC: {best_val_pr:.4f})")
        break

print(pd.DataFrame(epoch_rows).to_string(index=False))

# 8. Save best weights, reload into a fresh model, and assert logits match within 1e-6
ckpt_path = Path("models/cancel_mlp.pt")
torch.save(best_state, ckpt_path)

fresh_model = CancelMLP(input_dim)
fresh_model.load_state_dict(torch.load(ckpt_path, weights_only=True))
fresh_model.eval()
model.load_state_dict(best_state)
model.eval()

with torch.no_grad():
    orig_val_logits = model(X_val_t).numpy()
    fresh_val_logits = fresh_model(X_val_t).numpy()

max_logit_diff = float(np.max(np.abs(orig_val_logits - fresh_val_logits)))
assert max_logit_diff < 1e-6, f"Checkpoint reload mismatch: {max_logit_diff}"
print(f"\nSaved {ckpt_path} ({ckpt_path.stat().st_size / 1024:.1f} KB) | Reload val logit max diff: {max_logit_diff:.2e}")


import json
import joblib
from sklearn.metrics import confusion_matrix, precision_score, recall_score

def cost_per_1000(y_true, y_pred) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return float((120 * fn + 15 * fp) / len(y_true) * 1000.0)

# 9. Choose MLP threshold on VALIDATION predictions only (never test!)
with torch.no_grad():
    best_val_probs = torch.sigmoid(fresh_model(X_val_t)).numpy()
    mlp_test_probs = torch.sigmoid(fresh_model(torch.from_numpy(X_test))).numpy()

thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
mlp_t, mlp_val_cost = 0.5, float("inf")
for t in thresholds:
    c = cost_per_1000(y_val, (best_val_probs >= t).astype(int))
    if c < mlp_val_cost:
        mlp_t, mlp_val_cost = float(t), c

# 10. Load Stage 2 winner + threshold and compare both on the exact same test_df
s2_pipe = joblib.load("models/cancel_pipeline.joblib")
s2_t = float(json.loads(Path("models/cancel_threshold.json").read_text())["threshold"])
s2_test_probs = s2_pipe.predict_proba(test_df)[:, 1]

rows = []
for name, probs, thresh in [
    ("Stage 2 (LR default)", s2_test_probs, s2_t),
    ("Stage 3 (PyTorch MLP)", mlp_test_probs, mlp_t),
]:
    preds = (probs >= thresh).astype(int)
    rows.append({
        "model": name,
        "threshold": thresh,
        "test_pr_auc": float(average_precision_score(y_test, probs)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "cost_per_1000_inr": cost_per_1000(y_test, preds),
    })

comp_df = pd.DataFrame(rows)
print("\nTest Comparison (Stage 2 vs Stage 3 Neural Challenger):")
print(comp_df.round(4).to_string(index=False))