"""Small utility functions used across the project."""
import json
import random
from pathlib import Path

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Make runs reproducible."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def count_parameters(model) -> int:
    """Number of trainable parameters (shared/tied weights counted once)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def ensure_dirs(*paths) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path):
    """Load JSON, returning None if the file does not exist or is invalid."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def plot_history(history: dict):
    """Create a matplotlib figure with loss and accuracy curves.

    `history` has keys: epoch, train_loss, val_loss, train_acc, val_acc.
    Returns the Figure (caller decides to save or show it).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = history["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(epochs, history["train_loss"], marker="o", label="Training loss", color="#6C5CE7")
    axes[0].plot(epochs, history["val_loss"], marker="s", label="Validation loss", color="#00B894")
    axes[0].set_title("Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")

    axes[1].plot(epochs, [a * 100 for a in history["train_acc"]], marker="o",
                 label="Training accuracy", color="#6C5CE7")
    axes[1].plot(epochs, [a * 100 for a in history["val_acc"]], marker="s",
                 label="Validation accuracy", color="#00B894")
    axes[1].set_title("Next-Token Accuracy (top-1)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")

    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    return fig
