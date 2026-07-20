"""
model.py — CNN architecture for cat vocalization classification (PyTorch).

Architecture: 3-block Conv2D with BatchNorm, MaxPooling, Dropout,
followed by AdaptiveAvgPool2d and a small dense head.

AdaptiveAvgPool2d is used instead of Flatten to keep the parameter
count low — critical for avoiding overfitting on a 440-sample dataset.
"""

import torch
import torch.nn as nn


class CatMeowCNN(nn.Module):
    """
    Small CNN for mel-spectrogram classification.

    Parameters
    ----------
    num_classes : int
        Number of output classes (default: 3 — Food, Isolation, Brushing).
    """

    def __init__(self, num_classes=3):
        super().__init__()

        # ── Block 1 ───────────────────────────────────────────────────────
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        # ── Block 2 ───────────────────────────────────────────────────────
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.3),
        )

        # ── Block 3 ───────────────────────────────────────────────────────
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.4),
        )

        # ── Classifier Head ───────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),       # Global average pooling
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor, shape (B, 1, n_mels, time_frames)

        Returns
        -------
        logits : torch.Tensor, shape (B, num_classes)
        """
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.classifier(x)
        return x


def build_model(num_classes=3):
    """
    Build the CatMeowCNN and return it.

    Returns
    -------
    model : CatMeowCNN
    """
    model = CatMeowCNN(num_classes=num_classes)
    return model


def get_model_summary(input_shape=(1, 128, 47), num_classes=3):
    """Print a summary of the model architecture (useful for debugging)."""
    model = build_model(num_classes)
    dummy = torch.randn(1, *input_shape)
    print(model)
    print(f"\nInput shape:  {dummy.shape}")
    print(f"Output shape: {model(dummy).shape}")
    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params:     {total_params:,}")
    print(f"Trainable params: {trainable:,}")
    return model
