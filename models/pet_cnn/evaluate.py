import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# Make project root importable regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.pet_cnn.model import PetCNN
from src.dataset import create_dataloaders


CHECKPOINT_PATH = PROJECT_ROOT / "results" / "pet_cnn" / "petcnn_best.pth"
OUTPUT_DIR = PROJECT_ROOT / "results" / "pet_cnn" / "evaluation"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate the PetCNN checkpoint on the PetCNN validation split."
    )
    return parser.parse_args()


def main():
    parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load validation data using the PetCNN split and transforms
    _, val_loader, encoder = create_dataloaders(
        data_dir=str(PROJECT_ROOT / "data" / "oxford-iiit-pet"),
        batch_size=32
    )

    classes = encoder.classes_.tolist()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    model = PetCNN(num_classes=len(classes))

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

    print(f"\nValidation accuracy: {accuracy * 100:.2f}%")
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
        os.path.join(OUTPUT_DIR, "classification_report.csv")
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
    plt.title("PetCNN - Validation Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
        dpi=300
    )
    plt.close()

    # Save misclassified image details
    pd.DataFrame(misclassified).to_csv(
        os.path.join(OUTPUT_DIR, "misclassified_images.csv"),
        index=False
    )

    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
