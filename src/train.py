"""
train.py — Stratified 5-fold cross-validation training loop (PyTorch).

Usage:
    python src/train.py                          # default data dir
    python src/train.py --data_dir path/to/wavs  # custom data dir

Outputs:
    - Per-fold accuracy printed to stdout
    - Mean ± std CV accuracy
    - Best fold model saved to models/best_model.pth
    - Full evaluation (confusion matrix + classification report) from evaluate.py
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold

# Ensure the project root is on the path so we can import src.*
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing import build_dataset, augment_dataset, LABEL_NAMES
from src.model import build_model
from src.evaluate import run_evaluation


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch and return average loss."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for X_batch, y_batch in dataloader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)
        correct += (logits.argmax(dim=1) == y_batch).sum().item()
        total += X_batch.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_one_epoch(model, dataloader, criterion, device):
    """Evaluate on a dataset and return loss + accuracy."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for X_batch, y_batch in dataloader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        logits = model(X_batch)
        loss = criterion(logits, y_batch)

        total_loss += loss.item() * X_batch.size(0)
        correct += (logits.argmax(dim=1) == y_batch).sum().item()
        total += X_batch.size(0)

    return total_loss / total, correct / total


def make_dataloader(X, y, batch_size=16, shuffle=True):
    """Create a PyTorch DataLoader from numpy arrays."""
    # X shape: (N, n_mels, time, 1) → need (N, 1, n_mels, time) for PyTorch
    X_t = torch.FloatTensor(X).permute(0, 3, 1, 2)  # (N, 1, n_mels, time)
    y_t = torch.LongTensor(y)
    dataset = TensorDataset(X_t, y_t)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train(data_dir, n_splits=5, epochs=60, batch_size=16, augment_factor=2,
          patience=8, output_dir="models"):
    """
    Train the CNN using stratified k-fold cross-validation.

    Parameters
    ----------
    data_dir : str
        Directory containing .wav files.
    n_splits : int
        Number of CV folds.
    epochs : int
        Maximum training epochs per fold.
    batch_size : int
        Batch size.
    augment_factor : int
        Number of augmented copies per training sample.
    patience : int
        Early stopping patience (epochs without improvement).
    output_dir : str
        Directory to save the best model.

    Returns
    -------
    fold_accuracies : list of float
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── 1. Build dataset ──────────────────────────────────────────────────
    print("=" * 60)
    print("  [CAT]  Cat Vocalization Translator - Training")
    print("=" * 60)
    print(f"\nDevice: {device}")
    print(f"Loading data from: {data_dir}")

    X, y = build_dataset(data_dir)
    print(f"Total samples: {len(y)}")
    print(f"Input shape:   {X.shape[1:]}")
    print()

    # ── 2. Stratified K-Fold ──────────────────────────────────────────────
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_accuracies = []
    best_val_acc = 0.0
    best_model_state = None
    best_fold = -1
    best_val_idx = None

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"--- Fold {fold + 1}/{n_splits} -----------------------------")

        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Augment training data only
        X_train_aug, y_train_aug = augment_dataset(
            X_train, y_train, augment_factor=augment_factor
        )
        print(f"  Train: {len(y_train)} -> {len(y_train_aug)} (with augmentation)")
        print(f"  Val:   {len(y_val)}")

        # DataLoaders
        train_loader = make_dataloader(X_train_aug, y_train_aug, batch_size)
        val_loader = make_dataloader(X_val, y_val, batch_size, shuffle=False)

        # Build a fresh model per fold
        model = build_model(num_classes=len(LABEL_NAMES)).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-6
        )

        # Training loop with early stopping
        best_fold_val_loss = float("inf")
        best_fold_model_state = None
        patience_counter = 0

        for epoch in range(epochs):
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, device
            )
            val_loss, val_acc = evaluate_one_epoch(
                model, val_loader, criterion, device
            )
            scheduler.step(val_loss)

            # Early stopping check
            if val_loss < best_fold_val_loss:
                best_fold_val_loss = val_loss
                best_fold_model_state = {
                    k: v.cpu().clone() for k, v in model.state_dict().items()
                }
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

        # Restore best weights for this fold
        if best_fold_model_state is not None:
            model.load_state_dict(best_fold_model_state)
            model.to(device)

        # Final evaluation on this fold
        val_loss, val_acc = evaluate_one_epoch(
            model, val_loader, criterion, device
        )
        print(f"  val_accuracy = {val_acc:.4f}  |  val_loss = {val_loss:.4f}")
        fold_accuracies.append(val_acc)

        # Track best across all folds
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = best_fold_model_state
            best_fold = fold + 1
            best_val_idx = val_idx

    # ── 3. Summary ────────────────────────────────────────────────────────
    mean_acc = np.mean(fold_accuracies)
    std_acc = np.std(fold_accuracies)
    print()
    print("=" * 60)
    print(f"  Mean CV accuracy: {mean_acc:.4f} +/- {std_acc:.4f}")
    print(f"  Best fold: {best_fold} (val_accuracy = {best_val_acc:.4f})")
    print("=" * 60)

    # ── 4. Save best model ────────────────────────────────────────────────
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "best_model.pth")

    # Save full checkpoint for reproducibility
    best_model = build_model(num_classes=len(LABEL_NAMES))
    best_model.load_state_dict(best_model_state)

    torch.save({
        "model_state_dict": best_model_state,
        "num_classes": len(LABEL_NAMES),
        "label_names": LABEL_NAMES,
        "mean_cv_accuracy": mean_acc,
        "std_cv_accuracy": std_acc,
        "best_fold": best_fold,
        "input_shape": X.shape[1:],
    }, model_path)
    print(f"\n  Model saved to: {model_path}")

    # ── 5. Run evaluation on best fold's validation set ───────────────────
    print("\n--- Evaluation (best fold) ------------------------------")
    X_val_best = X[best_val_idx]
    y_val_best = y[best_val_idx]
    run_evaluation(best_model, X_val_best, y_val_best, output_dir=output_dir)

    return fold_accuracies


# ── CLI Entry Point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CatMeow classifier")
    parser.add_argument(
        "--data_dir",
        type=str,
        default=os.path.join("data", "catmeows"),
        help="Path to directory containing .wav files",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--augment_factor", type=int, default=2)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--output_dir", type=str, default="models")

    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        n_splits=args.folds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        augment_factor=args.augment_factor,
        patience=args.patience,
        output_dir=args.output_dir,
    )
