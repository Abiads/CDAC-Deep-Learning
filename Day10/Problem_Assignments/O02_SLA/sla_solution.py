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
    "cpu_util_pct",
    "p99_latency_ms",
    "error_rate_pct",
    "queue_depth",
    "gc_pause_ms",
    "deploy_churn_idx",
]


def set_seed(seed: int = SEED) -> torch.device:
    """Set NumPy/PyTorch seeds and return execution device."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    return device


def load_and_split_data(
    csv_path: str | Path = Path(__file__).resolve().parent / "cloud_sla_breaches.csv",
    test_size: float = 0.24,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Load telemetry CSV, perform stratified 76/24 split, and fit StandardScaler
    strictly on X_train_raw before transforming both splits to float32.
    """
    df = pd.read_csv(csv_path)
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df["sla_breached"].to_numpy(dtype=np.float32)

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
    copies: int = 3,
    noise_std: float = 0.10,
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


class SlaBreachNet(nn.Module):
    """Binary classifier (6 -> 24 -> 12 -> 1) returning raw logits."""

    def __init__(self, in_features: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 24),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(24, 12),
            nn.Tanh(),
            nn.Dropout(0.15),
            nn.Linear(12, 1),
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
    lr: float = 0.004,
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
    unseen_window: list[float],
    thresholds: tuple[float, ...] = (0.3, 0.5, 0.7),
) -> None:
    """Plot curves, compute validation ROC-AUC and threshold accuracies, plot CM, score unseen window."""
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
        xticklabels=["Healthy (0)", "Breach (1)"],
        yticklabels=["Healthy (0)", "Breach (1)"],
    )
    plt.title("Confusion Matrix (Threshold = 0.5)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    unseen_arr = np.array([unseen_window], dtype=np.float32)
    unseen_scaled = scaler.transform(unseen_arr).astype(np.float32)
    with torch.no_grad():
        breach_prob = torch.sigmoid(model(torch.from_numpy(unseen_scaled).to(device))).item()
    print(f"Unseen Window Breach Probability: {breach_prob:.2%} -> {'BREACH' if breach_prob >= 0.5 else 'HEALTHY'}")


def save_checkpoint(
    model: nn.Module,
    scaler: StandardScaler,
    save_path: str | Path,
    best_val_loss: float,
) -> bool:
    """Atomically save trained model weights and scaler stats with error handling."""
    path = Path(save_path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "model_state_dict": model.state_dict(),
        "best_val_loss": float(best_val_loss),
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
        "feature_cols": FEATURE_COLS,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, tmp_path)
        tmp_path.replace(path)
        print(f"[OK] Saved checkpoint -> {path}")
        return True
    except (OSError, PermissionError, RuntimeError) as exc:
        print(f"[ERROR] Failed to save checkpoint '{path}': {exc}")
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return False


def load_checkpoint(
    ckpt_path: str | Path,
    in_features: int,
    device: torch.device,
) -> tuple[SlaBreachNet, dict] | tuple[None, None]:
    """Load saved SlaBreachNet checkpoint safely and switch to eval()."""
    path = Path(ckpt_path)
    try:
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {path}")
        ckpt = torch.load(path, map_location=device, weights_only=False)
        if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
            raise KeyError("Checkpoint is missing 'model_state_dict'.")
        reloaded = SlaBreachNet(in_features=in_features).to(device)
        reloaded.load_state_dict(ckpt["model_state_dict"])
        reloaded.eval()
        print(f"[OK] Reloaded checkpoint <- {path} (best_val_loss={ckpt.get('best_val_loss'):.4f})")
        return reloaded, ckpt
    except (FileNotFoundError, KeyError, RuntimeError, OSError, ValueError) as exc:
        print(f"[ERROR] Failed to load checkpoint '{path}': {exc}")
        return None, None


def main() -> None:
    device = set_seed(SEED)
    X_train, X_val, y_train, y_val, scaler = load_and_split_data()
    X_train_aug, y_train_aug = augment_train_data(X_train, y_train, copies=3, noise_std=0.10, seed=SEED)
    train_loader, val_loader = build_dataloaders(X_train_aug, y_train_aug, X_val, y_val, batch_size=16)

    model = SlaBreachNet(in_features=len(FEATURE_COLS)).to(device)
    model, history, best_loss = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=300,
        patience=25,
        lr=0.004,
        weight_decay=1e-2,
    )

    unseen_window = [78.0, 460.0, 2.8, 64.0, 130.0, 0.6]
    evaluate_and_infer(
        model=model,
        scaler=scaler,
        X_val=X_val,
        y_val=y_val,
        history=history,
        device=device,
        unseen_window=unseen_window,
        thresholds=(0.3, 0.5, 0.7),
    )

    ckpt_path = Path(__file__).resolve().parent / "checkpoints" / "sla_breach_net.pt"
    if save_checkpoint(model, scaler, ckpt_path, best_loss):
        reloaded_model, _ = load_checkpoint(ckpt_path, in_features=len(FEATURE_COLS), device=device)
        if reloaded_model is not None:
            scaled_probe = scaler.transform(np.array([unseen_window], dtype=np.float32)).astype(np.float32)
            with torch.no_grad():
                p = torch.sigmoid(reloaded_model(torch.from_numpy(scaled_probe).to(device))).item()
            print(f"[Verified Reload] Unseen Window Breach Probability: {p:.2%}")


if __name__ == "__main__":
    main()
