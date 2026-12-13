import copy
from pathlib import Path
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
FEATURE_COLS = [
    "powerplay_runs",
    "powerplay_wickets",
    "death_over_economy",
    "dot_ball_pct",
    "boundary_rate",
    "dew_factor",
]


def set_seed(seed: int = SEED) -> torch.device:
    """Set NumPy/PyTorch seeds and return execution device."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    return device


def load_and_split_data(
    csv_path: str | Path = Path(__file__).resolve().parent / "t20_match_outcomes.csv",
    test_size: float = 0.25,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Load telemetry CSV, perform stratified 75/25 split, and fit StandardScaler
    strictly on X_train_raw before transforming both splits to float32.
    """
    df = pd.read_csv(csv_path)
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df["match_won"].to_numpy(dtype=np.float32)

    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val = scaler.transform(X_val_raw).astype(np.float32)
    return X_train, X_val, y_train, y_val, scaler


def augment_train_data(
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    copies: int = 4,
    noise_std: float = 0.12,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (X_aug, y_aug) with original rows plus `copies` Gaussian-jittered copies."""
    rng = np.random.default_rng(seed)
    X_list = [X_arr]
    y_list = [y_arr]
    for _ in range(copies):
        noise = rng.normal(loc=0.0, scale=noise_std, size=X_arr.shape).astype(np.float32)
        X_list.append(X_arr + noise)
        y_list.append(y_arr)
    return np.vstack(X_list), np.concatenate(y_list)


def build_dataloaders(
    X_train_aug: np.ndarray,
    y_train_aug: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int = 16,
) -> tuple[DataLoader, DataLoader]:
    """Wrap augmented training split and untouched validation split in DataLoaders."""
    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_train_aug.astype(np.float32)),
            torch.from_numpy(y_train_aug.astype(np.float32)).unsqueeze(1),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_val.astype(np.float32)),
            torch.from_numpy(y_val.astype(np.float32)).unsqueeze(1),
        ),
        batch_size=len(X_val),
        shuffle=False,
    )
    return train_loader, val_loader


class T20OutcomeNet(nn.Module):
    """Binary classifier (6 -> 32 -> 16 -> 1) returning raw logits."""

    def __init__(self, in_features: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(32, 16),
            nn.Tanh(),
            nn.Dropout(0.20),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_weight_frobenius_norm(model: nn.Module) -> float:
    """Sum Frobenius norms of all weight tensors in model.named_parameters()."""
    return sum(
        torch.norm(param, p="fro").item()
        for name, param in model.named_parameters()
        if "weight" in name
    )


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 300,
    patience: int = 25,
    lr: float = 0.005,
    weight_decay: float = 1e-2,
) -> tuple[nn.Module, dict[str, list[float]], float]:
    """Train with BCEWithLogitsLoss, Adam (weight_decay), Frobenius logging, and early stopping."""
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_loss = float("inf")
    best_state = None
    stale = 0
    history = {"train_loss": [], "val_loss": [], "frob_norm": []}

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * xb.size(0)

        train_loss = train_loss_sum / len(train_loader.dataset)
        model.eval()
        with torch.no_grad():
            vx, vy = next(iter(val_loader))
            val_loss = criterion(model(vx.to(device)), vy.to(device)).item()

        frob = compute_weight_frobenius_norm(model)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["frob_norm"].append(frob)

        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(f"Early stopping triggered at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"Best val loss: {best_loss:.4f}")
    return model, history, best_loss


def evaluate_and_infer(
    model: nn.Module,
    scaler: StandardScaler,
    X_val: np.ndarray,
    y_val: np.ndarray,
    history: dict[str, list[float]],
    device: torch.device,
    unseen_match: list[float],
    thresholds: tuple[float, ...] = (0.3, 0.5, 0.7),
) -> None:
    """Plot curves, compute validation ROC-AUC and threshold accuracies, plot CM, score unseen match."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history["train_loss"], label="Train")
    ax1.plot(history["val_loss"], label="Val")
    ax1.set_title("BCE Loss vs Epoch")
    ax1.legend()
    ax2.plot(history["frob_norm"], color="purple", label="Frobenius Norm")
    ax2.set_title("Weight Frobenius Norm")
    ax2.legend()
    plt.tight_layout()
    plt.show()

    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(torch.from_numpy(X_val).to(device))).cpu().numpy().ravel()

    print(f"ROC-AUC: {roc_auc_score(y_val, val_probs):.4f}")
    for thresh in thresholds:
        preds = (val_probs >= thresh).astype(int)
        print(f"Threshold {thresh:.1f} -> Accuracy: {accuracy_score(y_val, preds):.2%}")

    cm = confusion_matrix(y_val, (val_probs >= 0.5).astype(int))
    plt.figure(figsize=(4.5, 3.8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Loss (0)", "Win (1)"],
        yticklabels=["Loss (0)", "Win (1)"],
    )
    plt.title("Confusion Matrix (Threshold = 0.5)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    unseen_arr = np.array([unseen_match], dtype=np.float32)
    unseen_scaled = scaler.transform(unseen_arr).astype(np.float32)
    with torch.no_grad():
        win_prob = torch.sigmoid(model(torch.from_numpy(unseen_scaled).to(device))).item()
    print(f"Unseen Match Win Probability: {win_prob:.2%} -> {'WIN' if win_prob >= 0.5 else 'LOSS'}")


def main() -> None:
    device = set_seed(SEED)
    X_train, X_val, y_train, y_val, scaler = load_and_split_data()
    X_train_aug, y_train_aug = augment_train_data(X_train, y_train, copies=4, noise_std=0.12, seed=SEED)
    train_loader, val_loader = build_dataloaders(X_train_aug, y_train_aug, X_val, y_val, batch_size=16)

    model = T20OutcomeNet(in_features=len(FEATURE_COLS)).to(device)
    model, history, _ = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=300,
        patience=25,
        lr=0.005,
        weight_decay=1e-2,
    )

    unseen_match = [57.0, 1.0, 8.4, 43.5, 2.3, 0.35]
    evaluate_and_infer(
        model=model,
        scaler=scaler,
        X_val=X_val,
        y_val=y_val,
        history=history,
        device=device,
        unseen_match=unseen_match,
        thresholds=(0.3, 0.5, 0.7),
    )


if __name__ == "__main__":
    main()
