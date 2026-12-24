import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

# Make project root importable regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.pet_cnn.model import PetCNN
from src.dataset import create_dataloaders
from src.trainer import train_one_epoch, validate


# -----------------------------
# Configuration
# -----------------------------

SEED = 42
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001

DATA_DIR = PROJECT_ROOT / "data" / "oxford-iiit-pet"
RESULTS_DIR = PROJECT_ROOT / "results" / "pet_cnn"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train PetCNN from scratch on the Oxford-IIIT Pet dataset."
    )
    return parser.parse_args()


def main():
    parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # -----------------------------
    # Reproducibility
    # -----------------------------

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # -----------------------------
    # Device
    # -----------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    # -----------------------------
    # Load data
    # -----------------------------

    train_loader, val_loader, encoder = create_dataloaders(
        data_dir=str(DATA_DIR),
        batch_size=BATCH_SIZE
    )

    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))
    print("Number of classes:", len(encoder.classes_))

    # -----------------------------
    # Initialize model
    # -----------------------------

    model = PetCNN(num_classes=len(encoder.classes_))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # -----------------------------
    # Training loop
    # -----------------------------

    best_val_accuracy = 0.0

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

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

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_acc:.2f}% "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_acc:.2f}%"
        )

        # Save best checkpoint
        if val_acc > best_val_accuracy:

            best_val_accuracy = val_acc

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": val_acc,
                    "classes": encoder.classes_.tolist(),
                    "config": {
                        "seed": SEED,
                        "batch_size": BATCH_SIZE,
                        "learning_rate": LEARNING_RATE,
                        "image_size": 224
                    }
                },
                os.path.join(
                    RESULTS_DIR,
                    "petcnn_best.pth"
                )
            )

            print("Best checkpoint saved!")

    # Save training history
    pd.DataFrame(history).to_csv(
        os.path.join(RESULTS_DIR, "petcnn_history.csv"),
        index=False
    )

    print("\nTraining completed.")
    print("Best validation accuracy:", best_val_accuracy)


if __name__ == "__main__":
    main()
