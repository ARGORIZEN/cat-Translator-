"""
evaluate.py — Model evaluation: confusion matrix, classification report, per-class F1 (PyTorch).

Can be used standalone or called from train.py after training completes.

Usage (standalone):
    python src/evaluate.py --model models/best_model.pth --data_dir data/catmeows
"""

import os
import sys
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (safe for headless / CI)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# Ensure project root is on the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing import LABEL_NAMES


@torch.no_grad()
def run_evaluation(model, X_val, y_val, output_dir="models"):
    """
    Run full evaluation on a validation set and save results.

    Parameters
    ----------
    model : nn.Module or CatMeowCNN
        Trained PyTorch model.
    X_val : np.ndarray, shape (N, n_mels, time, 1)
        Validation features.
    y_val : np.ndarray, shape (N,)
        Validation labels.
    output_dir : str
        Directory to save confusion matrix image.
    """
    model.eval()
    device = next(model.parameters()).device

    # Convert to PyTorch tensors — (N, n_mels, time, 1) → (N, 1, n_mels, time)
    X_t = torch.FloatTensor(X_val).permute(0, 3, 1, 2).to(device)

    # Predictions
    logits = model(X_t)
    y_probs = torch.softmax(logits, dim=1).cpu().numpy()
    y_pred = y_probs.argmax(axis=1)

    # Classification report
    report = classification_report(
        y_val, y_pred,
        target_names=LABEL_NAMES,
        digits=3,
        zero_division=0,
    )
    print("\n  Classification Report:")
    print("  " + report.replace("\n", "\n  "))

    # Confusion matrix
    cm = confusion_matrix(y_val, y_pred)
    _save_confusion_matrix(cm, output_dir)

    # Per-class accuracy
    print("  Per-class accuracy:")
    for i, name in enumerate(LABEL_NAMES):
        mask = y_val == i
        if mask.sum() > 0:
            acc = (y_pred[mask] == i).mean()
            print(f"    {name:>12s}: {acc:.3f}  ({mask.sum()} samples)")

    return report, cm


def _save_confusion_matrix(cm, output_dir):
    """Plot and save a confusion matrix heatmap."""
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        ax=ax,
        linewidths=0.5,
        linecolor="gray",
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title("Confusion Matrix — Best Fold", fontsize=14)
    plt.tight_layout()

    path = os.path.join(output_dir, "confusion_matrix.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\n  Confusion matrix saved to: {path}")


# ── CLI Entry Point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained model")
    parser.add_argument("--model", type=str, default="models/best_model.pth")
    parser.add_argument(
        "--data_dir",
        type=str,
        default=os.path.join("data", "catmeows"),
    )
    args = parser.parse_args()

    from src.preprocessing import build_dataset
    from src.model import build_model

    print("Loading model...")
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
    model = build_model(num_classes=checkpoint["num_classes"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Building dataset...")
    X, y = build_dataset(args.data_dir)

    run_evaluation(model, X, y)
