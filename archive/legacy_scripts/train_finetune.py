"""Archived legacy ResNet18 fine-tuning experiment (pre-official split).

Preserved for reference. The maintained pipeline is ``models/resnet18/train.py``.
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.resnet18.model import PetResNet18
from archive.legacy_scripts.resnet_data_loader import create_resnet_dataloaders
from src.trainer import train_one_epoch, validate


RESULTS_DIR = PROJECT_ROOT / "results" / "resnet18"


def main():
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load the same training and validation data
    train_loader, val_loader, encoder = create_resnet_dataloaders(
        str(PROJECT_ROOT / "data" / "oxford-iiit-pet"),
        batch_size=32
    )

    num_classes = len(encoder.classes_)

    # 2. Load our best feature-extraction checkpoint
    checkpoint = torch.load(
        RESULTS_DIR / "resnet18_best.pth",
        map_location=device,
        weights_only=False
    )

    model = PetResNet18(
        num_classes=num_classes,
        pretrained=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    # 3. Freeze the entire network
    for param in model.parameters():
        param.requires_grad = False

    # 4. Unfreeze layer4 and the classifier
    for param in model.model.layer4.parameters():
        param.requires_grad = True

    for param in model.model.fc.parameters():
        param.requires_grad = True

    model = model.to(device)

    # 5. Different learning rates for different layers
    optimizer = torch.optim.Adam([
        {
            "params": model.model.layer4.parameters(),
            "lr": 0.00001
        },
        {
            "params": model.model.fc.parameters(),
            "lr": 0.0001
        }
    ], weight_decay=0.0001)

    criterion = nn.CrossEntropyLoss()

    epochs = 10
    best_val_accuracy = 0.0
    history = []

    # 6. Fine-tuning loop
    for epoch in range(epochs):

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc = validate(
            model, val_loader, criterion, device
        )

        history.append({
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc
        })

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_acc:.2f}% "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_acc:.2f}%"
        )

        # 7. Save the best fine-tuned model
        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_accuracy": val_acc,
                "classes": encoder.classes_.tolist(),
                "architecture": "resnet18_finetuned",
                "config": {
                    "unfrozen_layers": ["layer4", "fc"],
                    "layer4_lr": 0.00001,
                    "fc_lr": 0.0001
                }
            }, RESULTS_DIR / "resnet18_finetuned_best.pth")

            print("Best fine-tuned checkpoint saved!")

    # 8. Save training history
    pd.DataFrame(history).to_csv(
        RESULTS_DIR / "resnet18_finetuned_history.csv",
        index=False
    )

    print("\nFine-tuning complete.")
    print(f"Best validation accuracy: {best_val_accuracy:.2f}%")


if __name__ == "__main__":
    main()
