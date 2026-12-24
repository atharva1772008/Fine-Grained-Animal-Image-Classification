"""Archived legacy ResNet18 stage-1 experiment (pre-official split).

Preserved for reference. The maintained pipeline is ``models/resnet18/train.py``.
"""

import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.resnet18.model import PetResNet18
from archive.legacy_scripts.resnet_data_loader import create_resnet_dataloaders
from src.trainer import train_one_epoch, validate


# Configuration
SEED = 42
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.001

RESULTS_DIR = PROJECT_ROOT / "results" / "resnet18"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# Load dataset
train_loader, val_loader, encoder = create_resnet_dataloaders(
    data_dir=str(PROJECT_ROOT / "data" / "oxford-iiit-pet"),
    batch_size=BATCH_SIZE
)

print("Training images:", len(train_loader.dataset))
print("Validation images:", len(val_loader.dataset))
print("Classes:", len(encoder.classes_))

# Initialize model
model = PetResNet18(
    num_classes=len(encoder.classes_),
    pretrained=True
).to(device)

# Only train the new classification layer
optimizer = optim.Adam(
    model.model.fc.parameters(),
    lr=LEARNING_RATE
)

criterion = nn.CrossEntropyLoss()

best_val_accuracy = 0.0

history = []

# Training loop
for epoch in range(EPOCHS):

    train_loss, train_acc = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        device
    )

    val_loss, val_acc = validate(
        model,
        val_loader,
        criterion,
        device
    )

    history.append({
        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "val_loss": val_loss,
        "val_accuracy": val_acc
    })

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_acc:.2f}% "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_acc:.2f}%"
    )

    if val_acc > best_val_accuracy:

        best_val_accuracy = val_acc

        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_accuracy": val_acc,
            "classes": encoder.classes_.tolist(),
            "architecture": "resnet18",
            "config": {
                "seed": SEED,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "image_size": 224,
                "pretrained": True
            }
        }, RESULTS_DIR / "resnet18_best.pth")

        print("Best ResNet18 checkpoint saved!")

# Save history
pd.DataFrame(history).to_csv(
    RESULTS_DIR / "resnet18_history.csv",
    index=False
)

print("\nTraining completed.")
print("Best validation accuracy:", best_val_accuracy)
