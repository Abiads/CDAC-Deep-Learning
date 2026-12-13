import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

SEED = 42


def run_toy_linear_adam_pytorch(device):
    """Part 1: Mini-batch Adam on synthetic linear regression (matches Lab 01)."""
    rng = np.random.default_rng(SEED)
    X_toy = rng.normal(0.0, 1.0, size=(120, 2)).astype(np.float32)
    w_true = np.array([[2.0], [-1.5]], dtype=np.float32)
    b_true = np.array([[0.5]], dtype=np.float32)
    Y_toy = X_toy @ w_true + b_true + rng.normal(0.0, 0.1, size=(120, 1)).astype(np.float32)

    X_t = torch.from_numpy(X_toy).to(device)
    Y_t = torch.from_numpy(Y_toy).to(device)
    loader = DataLoader(TensorDataset(X_t, Y_t), batch_size=24, shuffle=True)

    lin_model = nn.Linear(2, 1).to(device)
    nn.init.zeros_(lin_model.weight)
    nn.init.zeros_(lin_model.bias)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(lin_model.parameters(), lr=0.08, betas=(0.9, 0.999), eps=1e-8)

    steps = 0
    for _ in range(25):
        lin_model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(lin_model(xb), yb)
            loss.backward()
            optimizer.step()
            steps += 1

    lin_model.eval()
    with torch.no_grad():
        final_mse = criterion(lin_model(X_t), Y_t).item()
        w_est = lin_model.weight.detach().cpu().numpy().ravel().round(3)
        b_est = lin_model.bias.detach().cpu().numpy().ravel().round(3)
    print(f"[Toy Linear] Final MSE: {final_mse:.5f} | w: {w_est} | b: {b_est} | steps: {steps}")


class MoonsMLP(nn.Module):
    def __init__(self, in_features=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 24),
            nn.Tanh(),
            nn.Linear(24, 24),
            nn.Tanh(),
            nn.Linear(24, 1),
        )

    def forward(self, x):
        return self.net(x)


def train_moons_pytorch(X_train, Y_train, X_val, Y_val, device, use_adam=True, lr=0.01, epochs=40, batch_size=32):
    torch.manual_seed(SEED)
    model = MoonsMLP(X_train.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = (
        torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
        if use_adam
        else torch.optim.SGD(model.parameters(), lr=lr)
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(Y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    X_val_t = torch.from_numpy(X_val).to(device)
    Y_val_t = torch.from_numpy(Y_val).to(device)

    val_losses = []
    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), Y_val_t).item()
        val_losses.append(val_loss)

    return model, val_losses


def evaluate_moons(model, X_test, Y_test, device, label):
    criterion = nn.BCEWithLogitsLoss()
    X_te_t = torch.from_numpy(X_test).to(device)
    Y_te_t = torch.from_numpy(Y_test).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(X_te_t)
        test_bce = criterion(logits, Y_te_t).item()
        probs = torch.sigmoid(logits).cpu().numpy()

    acc = float(np.mean((probs >= 0.5) == Y_test))
    print(f"{label:24s} Test BCE: {test_bce:.4f} | Acc: {acc:.2%}")
    return probs


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Part 1: Toy Linear Regression with Mini-Batch Adam
    run_toy_linear_adam_pytorch(device)

    # Part 2: Non-Linear Classification (make_moons) with SGD vs Adam
    X_raw, y_1d = make_moons(n_samples=600, noise=0.22, random_state=SEED)
    X_tv, X_te, y_tv, y_te = train_test_split(
        X_raw, y_1d, test_size=0.20, random_state=SEED, stratify=y_1d
    )
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tv, y_tv, test_size=0.25, random_state=SEED, stratify=y_tv
    )

    mean = np.mean(X_tr, axis=0, keepdims=True)
    std = np.std(X_tr, axis=0, keepdims=True) + 1e-8

    X_train = ((X_tr - mean) / std).astype(np.float32)
    X_val = ((X_va - mean) / std).astype(np.float32)
    X_test = ((X_te - mean) / std).astype(np.float32)

    Y_train = y_tr.reshape(-1, 1).astype(np.float32)
    Y_val = y_va.reshape(-1, 1).astype(np.float32)
    Y_test = y_te.reshape(-1, 1).astype(np.float32)

    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    m_sgd, v_sgd = train_moons_pytorch(
        X_train, Y_train, X_val, Y_val, device, use_adam=False, lr=0.05, epochs=40, batch_size=32
    )
    m_adam, v_adam = train_moons_pytorch(
        X_train, Y_train, X_val, Y_val, device, use_adam=True, lr=0.01, epochs=40, batch_size=32
    )

    evaluate_moons(m_sgd, X_test, Y_test, device, "PyTorch Mini-Batch SGD")
    probs_te = evaluate_moons(m_adam, X_test, Y_test, device, "PyTorch Mini-Batch Adam")

    plt.figure(figsize=(8.5, 4.5))
    plt.plot(v_sgd, label="PyTorch Mini-Batch SGD", linewidth=1.8)
    plt.plot(v_adam, label="PyTorch Mini-Batch Adam", linewidth=1.8)
    plt.title("PyTorch Validation BCE Loss Across Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Validation BCE Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    preds_te = (probs_te >= 0.5).astype(np.float32)
    mis_idx = np.where(preds_te[:, 0] != Y_test[:, 0])[0]
    print(f"Total test samples: {Y_test.shape[0]} | Misclassified: {mis_idx.size}")
    for i in mis_idx[:5]:
        print(f"  idx={i:3d} | x={np.round(X_test[i], 2)} | y={int(Y_test[i, 0])} | p={probs_te[i, 0]:.3f}")


if __name__ == "__main__":
    main()
