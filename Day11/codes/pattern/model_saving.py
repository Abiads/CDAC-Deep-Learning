"""
PyTorch Model Saving & Loading Template (Standalone with Error Handling)
----------------------------------------------------------------------
Demonstrates safe checkpoint saving, loading, and verification in PyTorch
as a separate module without modifying existing training scripts.
"""

from pathlib import Path
from typing import Any
import torch
import torch.nn as nn


class DemoNet(nn.Module):
    """Fallback architecture (matches SlaBreachNet 6 -> 24 -> 12 -> 1) if run standalone."""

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


def save_weights_only(model: nn.Module, save_path: str | Path) -> bool:
    """Save only model.state_dict() safely using an atomic temp file."""
    path = Path(save_path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), tmp_path)
        tmp_path.replace(path)
        print(f"[OK] Saved state_dict -> {path}")
        return True
    except (OSError, PermissionError, RuntimeError) as exc:
        print(f"[ERROR] Failed to save weights to '{path}': {exc}")
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return False


def load_weights_only(
    model: nn.Module,
    ckpt_path: str | Path,
    device: torch.device,
    strict: bool = True,
) -> nn.Module | None:
    """Load state_dict into an already-instantiated model and switch to eval()."""
    path = Path(ckpt_path)
    try:
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {path}")
        state_dict = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict, strict=strict)
        model.to(device).eval()
        print(f"[OK] Loaded state_dict <- {path}")
        return model
    except FileNotFoundError as exc:
        print(f"[ERROR] Missing file: {exc}")
    except RuntimeError as exc:
        print(f"[ERROR] Architecture / key mismatch loading '{path}': {exc}")
    except (OSError, ValueError) as exc:
        print(f"[ERROR] Corrupt or unreadable checkpoint '{path}': {exc}")
    return None


def save_full_checkpoint(
    model: nn.Module,
    save_path: str | Path,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int = 0,
    val_loss: float | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> bool:
    """Save model state_dict, optimizer state_dict, and training metadata."""
    path = Path(save_path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    payload: dict[str, Any] = {
        "epoch": epoch,
        "val_loss": val_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "extra_meta": extra_meta or {},
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, tmp_path)
        tmp_path.replace(path)
        print(f"[OK] Saved full checkpoint (epoch={epoch}) -> {path}")
        return True
    except (OSError, PermissionError, RuntimeError, TypeError) as exc:
        print(f"[ERROR] Failed to save checkpoint '{path}': {exc}")
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return False


def load_full_checkpoint(
    model: nn.Module,
    ckpt_path: str | Path,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any] | None:
    """Restore model (and optional optimizer) from a full checkpoint dictionary."""
    path = Path(ckpt_path)
    try:
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {path}")
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise KeyError("Checkpoint is missing required key 'model_state_dict'.")

        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device).eval()

        if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        print(
            f"[OK] Restored checkpoint <- {path} "
            f"(epoch={checkpoint.get('epoch')}, val_loss={checkpoint.get('val_loss')})"
        )
        return checkpoint
    except FileNotFoundError as exc:
        print(f"[ERROR] Missing file: {exc}")
    except KeyError as exc:
        print(f"[ERROR] Invalid checkpoint format in '{path}': {exc}")
    except RuntimeError as exc:
        print(f"[ERROR] Model/optimizer mismatch in '{path}': {exc}")
    except (OSError, ValueError) as exc:
        print(f"[ERROR] Failed to read checkpoint '{path}': {exc}")
    return None


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = Path(__file__).resolve().parent / "checkpoints"

    # Build a sample model & optimizer (or import SlaBreachNet from your script)
    model = DemoNet(in_features=6).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004, weight_decay=1e-2)

    # 1. Recommended: save & reload weights only (state_dict)
    weights_file = base_dir / "sla_weights.pt"
    if save_weights_only(model, weights_file):
        reloaded = DemoNet(in_features=6)
        load_weights_only(reloaded, weights_file, device=device)

    # 2. Full training checkpoint (resumable training + metadata)
    ckpt_file = base_dir / "sla_checkpoint.pth"
    if save_full_checkpoint(
        model=model,
        save_path=ckpt_file,
        optimizer=optimizer,
        epoch=42,
        val_loss=0.1825,
        extra_meta={"feature_cols": 6},
    ):
        resumed_model = DemoNet(in_features=6)
        resumed_opt = torch.optim.Adam(resumed_model.parameters(), lr=0.004)
        load_full_checkpoint(resumed_model, ckpt_file, device=device, optimizer=resumed_opt)

    # 3. Error-handling demo on a missing file
    load_weights_only(DemoNet(in_features=6), base_dir / "does_not_exist.pt", device=device)


if __name__ == "__main__":
    main()
