import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Step 1: Load/generate 50 records, Stratified 76/24 split & StandardScaler (fit on train only)
import os
if os.path.exists("cloud_sla_breaches.csv"):
    df = pd.read_csv("cloud_sla_breaches.csv")
else:
    rng = np.random.default_rng(42)
    n = 50
    cpu = rng.uniform(20, 98, n)
    p99 = rng.uniform(50, 900, n)
    err = rng.uniform(0.0, 5.0, n)
    q_depth = rng.integers(1, 150, n)
    gc = rng.uniform(5, 250, n)
    churn = rng.integers(0, 12, n)
    score = 0.03 * cpu + 0.004 * q_depth * (gc / 50.0) + 0.4 * err + 0.002 * p99
    breached = (score > np.median(score)).astype(int)
    df = pd.DataFrame({"cpu_util_pct": cpu, "p99_latency_ms": p99, "error_rate_pct": err,
                       "queue_depth": q_depth, "gc_pause_ms": gc, "deploy_churn_idx": churn, "sla_breached": breached})
X = df.drop(columns=["sla_breached"]).values
y = df["sla_breached"].values
X_train_raw, X_val_raw, y_train_raw, y_val = train_test_split(X, y, test_size=0.24, stratify=y, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw)
X_val_scaled = scaler.transform(X_val_raw)
print(f"Train: {X_train_scaled.shape}, Val: {X_val_scaled.shape}")

# Step 2: Gaussian jitter augmentation (copies=3, noise_std=0.10) on train only
def augment_tabular(X_in, y_in, copies=3, noise_std=0.10, seed=42):
    rng = np.random.default_rng(seed)
    X_list, y_list = [X_in], [y_in]
    for _ in range(copies):
        X_list.append(X_in + rng.normal(0.0, noise_std, size=X_in.shape))
        y_list.append(y_in)
    return np.vstack(X_list), np.concatenate(y_list)

X_train_aug, y_train_aug = augment_tabular(X_train_scaled, y_train_raw, copies=3, noise_std=0.10)
train_ds = TensorDataset(torch.tensor(X_train_aug, dtype=torch.float32), torch.tensor(y_train_aug, dtype=torch.float32).unsqueeze(1))
train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
print(f"Augmented train shape: {X_train_aug.shape}")

# Step 3: SlaBreachNet (6 -> 24 -> 12 -> 1) with ReLU, Tanh, Dropout(0.25, 0.15)
class SlaBreachNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 24), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(24, 12), nn.Tanh(), nn.Dropout(0.15),
            nn.Linear(12, 1),
        )
    def forward(self, x):
        return self.net(x)

model = SlaBreachNet()
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.004, weight_decay=1e-2)
print(model)

# Step 4: Regularized training, Frobenius norm tracking & Early Stopping (patience=25)
train_losses, val_losses, frob_norms = [], [], []
best_val_loss = float("inf")
best_state = copy.deepcopy(model.state_dict())
wait = 0
X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

for epoch in range(200):
    model.train()
    ep_loss = 0.0
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        ep_loss += loss.item() * len(xb)
    train_losses.append(ep_loss / len(train_ds))
    frob = sum(torch.norm(p, p="fro").item() ** 2 for n, p in model.named_parameters() if "weight" in n) ** 0.5
    frob_norms.append(frob)
    model.eval()
    with torch.no_grad():
        v_loss = criterion(model(X_val_t), y_val_t).item()
    val_losses.append(v_loss)
    if v_loss < best_val_loss:
        best_val_loss = v_loss
        best_state = copy.deepcopy(model.state_dict())
        wait = 0
    else:
        wait += 1
        if wait >= 25:
            print(f"Early stopping at epoch {epoch+1}, best val loss: {best_val_loss:.4f}")
            break
model.load_state_dict(best_state)

# Step 5: Plots, threshold accuracies (0.3, 0.5, 0.7), confusion matrix & unseen window
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(train_losses, label="Train Loss"); axes[0].plot(val_losses, label="Val Loss"); axes[0].legend(); axes[0].set_title("Loss")
axes[1].plot(frob_norms, label="Frobenius Norm"); axes[1].legend(); axes[1].set_title("Weight Frobenius Norm")
plt.show()

model.eval()
with torch.no_grad():
    probs = torch.sigmoid(model(X_val_t)).numpy().ravel()
for th in [0.3, 0.5, 0.7]:
    acc = accuracy_score(y_val, (probs >= th).astype(int))
    print(f"Threshold {th}: Val Accuracy = {acc:.4f}")
print("Confusion Matrix (0.5):\n", confusion_matrix(y_val, (probs >= 0.5).astype(int)))

unseen = scaler.transform([[85.0, 620.0, 2.5, 110, 180.0, 6]])
with torch.no_grad():
    p_breach = torch.sigmoid(model(torch.tensor(unseen, dtype=torch.float32))).item()
print(f"Unseen service window breach probability: {p_breach:.4f}")
