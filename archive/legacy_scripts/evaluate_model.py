"""Archived legacy evaluation of the pre-official ResNet18 experiment.

Preserved for reference. The maintained evaluation is
``models/resnet18/evaluate.py``.
"""

import os
import sys
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.resnet18.model import PetResNet18
from archive.legacy_scripts.resnet_data_loader import create_resnet_dataloaders


RESULTS_DIR = PROJECT_ROOT / "results" / "resnet18"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = RESULTS_DIR / "evaluation"
    os.makedirs(output_dir, exist_ok=True)

    # Load validation data
    _, val_loader, encoder = create_resnet_dataloaders(
        str(PROJECT_ROOT / "data" / "oxford-iiit-pet"),
        batch_size=32
    )

    classes = encoder.classes_.tolist()

    # Load fine-tuned model
    checkpoint = torch.load(
        RESULTS_DIR / "resnet18_finetuned_best.pth",
        map_location=device,
        weights_only=False
    )

    model = PetResNet18(
        num_classes=len(classes),
        pretrained=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    y_true = []
    y_pred = []
    misclassified = []

    # Run predictions
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            predictions = outputs.argmax(dim=1).cpu()

            y_true.extend(labels.numpy())
            y_pred.extend(predictions.numpy())

            for i in range(len(labels)):
                if labels[i].item() != predictions[i].item():
                    misclassified.append({
                        "true_breed": classes[labels[i].item()],
                        "predicted_breed": classes[predictions[i].item()]
                    })

    # Overall accuracy
    accuracy = accuracy_score(y_true, y_pred)

    print(f"\nValidation accuracy: {accuracy * 100:.2f}%")

    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(
        output_dir / "classification_report.csv"
    )

    print("\nClassification report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0
    ))

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(classes)))
    )

    plt.figure(figsize=(20, 18))
    sns.heatmap(
        cm,
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes
    )

    plt.xlabel("Predicted breed")
    plt.ylabel("Actual breed")
    plt.title("ResNet18 Fine-tuned - Confusion Matrix")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        output_dir / "confusion_matrix.png",
        dpi=300
    )
    plt.close()

    # Save misclassified samples
    pd.DataFrame(misclassified).to_csv(
        output_dir / "misclassified_images.csv",
        index=False
    )

    print(f"\nMisclassified images: {len(misclassified)}")
    print(f"Results saved in: {output_dir}")


if __name__ == "__main__":
    main()
