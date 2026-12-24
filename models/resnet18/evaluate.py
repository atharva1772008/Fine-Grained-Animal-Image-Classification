import argparse
import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# Make project root importable regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.resnet18.model import PetResNet18
from src.official_data_loader import create_official_dataloaders


CHECKPOINT_PATH = (
    PROJECT_ROOT / "results" / "resnet18" / "resnet18_official_finetuned_best.pth"
)
OUTPUT_DIR = PROJECT_ROOT / "results" / "resnet18" / "official_evaluation"
IMAGE_DIR = PROJECT_ROOT / "data" / "oxford-iiit-pet" / "images"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the official fine-tuned ResNet18 checkpoint on the "
            "official Oxford-IIIT Pet validation split."
        )
    )
    return parser.parse_args()


def save_error_analysis(misclassified, output_dir):
    """Generate confusion-pair and error-gallery outputs from misclassifications."""

    if not misclassified:
        return

    df = pd.DataFrame(misclassified)

    pairs = (
        df.groupby(["true_breed", "predicted_breed"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )

    pairs = pairs[
        pairs["true_breed"] != pairs["predicted_breed"]
    ]

    pairs.to_csv(
        output_dir / "breed_confusion_pairs.csv",
        index=False
    )

    # Display examples from the most frequent confusion pairs
    top_pairs = pairs.head(6)

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes = axes.flatten()

    for ax, (_, pair) in zip(axes, top_pairs.iterrows()):
        matching = df[
            (df["true_breed"] == pair["true_breed"]) &
            (df["predicted_breed"] == pair["predicted_breed"])
        ]

        filename = matching.iloc[0]["image"]
        image = Image.open(IMAGE_DIR / filename).convert("RGB")

        ax.imshow(image)
        ax.set_title(
            f"Actual: {pair['true_breed']}\n"
            f"Predicted: {pair['predicted_breed']}\n"
            f"Occurrences: {pair['count']}",
            fontsize=9
        )
        ax.axis("off")

    for ax in axes[len(top_pairs):]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_dir / "top_confusion_examples.png", dpi=250)
    plt.close(fig)

    # Complete gallery of errors from the top 5 confusion pairs
    top_pairs = pairs.head(5)
    selected = []

    for _, pair in top_pairs.iterrows():
        matching = df[
            (df["true_breed"] == pair["true_breed"]) &
            (df["predicted_breed"] == pair["predicted_breed"])
        ]
        for _, row in matching.iterrows():
            selected.append(row)

    if not selected:
        return

    cols = 4
    rows = math.ceil(len(selected) / cols)

    fig, axes = plt.subplots(
        rows, cols,
        figsize=(16, 4 * rows),
        squeeze=False
    )

    for ax, row in zip(axes.flatten(), selected):
        image = Image.open(IMAGE_DIR / row["image"]).convert("RGB")
        ax.imshow(image)
        ax.set_title(
            f"Actual: {row['true_breed']}\n"
            f"Predicted: {row['predicted_breed']}",
            fontsize=9
        )
        ax.axis("off")

    for ax in axes.flatten()[len(selected):]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_dir / "complete_error_gallery.png", dpi=250)
    plt.close(fig)


def main():
    parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load the official train/validation split
    _, val_loader, encoder = create_official_dataloaders(
        batch_size=32
    )

    classes = encoder.classes_.tolist()

    # Load the best clean fine-tuned checkpoint
    checkpoint = torch.load(
        CHECKPOINT_PATH,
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

    val_dataset = val_loader.dataset
    sample_index = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1).cpu()

            y_true.extend(labels.tolist())
            y_pred.extend(predictions.tolist())

            for i in range(len(labels)):
                true_label = labels[i].item()
                pred_label = predictions[i].item()

                if true_label != pred_label:
                    misclassified.append({
                        "image": os.path.basename(
                            val_dataset.image_paths[sample_index]
                        ),
                        "true_breed": classes[true_label],
                        "predicted_breed": classes[pred_label]
                    })

                sample_index += 1

    accuracy = accuracy_score(y_true, y_pred)

    print(f"\nOfficial validation accuracy: {accuracy * 100:.2f}%")
    print(f"Misclassified images: {len(misclassified)}")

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
        OUTPUT_DIR / "classification_report.csv"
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

    plt.figure(figsize=(22, 19))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar()
    plt.xticks(range(len(classes)), classes, rotation=90)
    plt.yticks(range(len(classes)), classes, rotation=0)
    plt.xlabel("Predicted breed")
    plt.ylabel("Actual breed")
    plt.title("Official Validation - Fine-tuned ResNet18")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=300
    )
    plt.close()

    # Save misclassified image details
    pd.DataFrame(misclassified).to_csv(
        OUTPUT_DIR / "misclassified_images.csv",
        index=False
    )

    # Preserve the original error-analysis outputs
    save_error_analysis(misclassified, OUTPUT_DIR)

    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
