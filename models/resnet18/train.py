import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import pandas as pd

# Make project root importable regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.resnet18.model import PetResNet18
from src.official_data_loader import create_official_dataloaders
from src.trainer import train_one_epoch, validate


RESULTS_DIR = PROJECT_ROOT / "results" / "resnet18"
STAGE1_CHECKPOINT = RESULTS_DIR / "resnet18_official_feature_best.pth"
STAGE1_HISTORY = RESULTS_DIR / "resnet18_official_feature_history.csv"
STAGE2_CHECKPOINT = RESULTS_DIR / "resnet18_official_finetuned_best.pth"
STAGE2_HISTORY = RESULTS_DIR / "resnet18_official_finetuned_history.csv"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train ResNet18 on the official Oxford-IIIT Pet train/validation "
            "split using the two-stage feature extraction and fine-tuning pipeline."
        )
    )
    return parser.parse_args()


def run_training_stage(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    device,
    epochs,
    checkpoint_path,
    history_path,
    encoder,
    stage_name
):
    best_accuracy = 0.0
    history = []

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
            f"{stage_name} | Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}%"
        )

        if val_acc > best_accuracy:
            best_accuracy = val_acc

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "val_accuracy": val_acc,
                "classes": encoder.classes_.tolist(),
                "architecture": "resnet18_official"
            }, checkpoint_path)

            print("Best checkpoint saved.")

    pd.DataFrame(history).to_csv(history_path, index=False)

    return best_accuracy


def main():
    parse_args()

    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"Using device: {device}")

    train_loader, val_loader, encoder = (
        create_official_dataloaders(batch_size=32)
    )

    # Stage 1: Fresh ImageNet pretrained model
    model = PetResNet18(
        num_classes=len(encoder.classes_),
        pretrained=True
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.model.fc.parameters(),
        lr=0.001
    )

    print("\n========== STAGE 1: FEATURE EXTRACTION ==========")

    stage1_accuracy = run_training_stage(
        model,
        train_loader,
        val_loader,
        optimizer,
        criterion,
        device,
        epochs=15,
        checkpoint_path=STAGE1_CHECKPOINT,
        history_path=STAGE1_HISTORY,
        encoder=encoder,
        stage_name="Feature Extraction"
    )

    # Stage 2: Load best stage 1 checkpoint
    checkpoint = torch.load(
        STAGE1_CHECKPOINT,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    # Unfreeze layer4 and classifier
    for param in model.parameters():
        param.requires_grad = False

    for param in model.model.layer4.parameters():
        param.requires_grad = True

    for param in model.model.fc.parameters():
        param.requires_grad = True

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

    print("\n========== STAGE 2: FINE-TUNING ==========")

    stage2_accuracy = run_training_stage(
        model,
        train_loader,
        val_loader,
        optimizer,
        criterion,
        device,
        epochs=10,
        checkpoint_path=STAGE2_CHECKPOINT,
        history_path=STAGE2_HISTORY,
        encoder=encoder,
        stage_name="Fine-tuning"
    )

    print("\n========== EXPERIMENT COMPLETE ==========")
    print(f"Best feature extraction accuracy: {stage1_accuracy:.2f}%")
    print(f"Best fine-tuning accuracy: {stage2_accuracy:.2f}%")


if __name__ == "__main__":
    main()
