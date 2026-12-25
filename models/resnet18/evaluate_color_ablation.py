
"""
RGB vs Grayscale Ablation Experiment for ResNet18.

Question:
Does removing colour information change ResNet18's
classification behaviour for Bengal and Egyptian Mau?

Conditions:
1. Original RGB images.
2. Grayscale images replicated across 3 channels.

No retraining is performed.

Uses the same:
- Fine-tuned checkpoint.
- Official trainval annotations.
- Stratified 80/20 split, random_state=42.
- 224x224 resolution.
- ImageNet normalization.

Outputs:
results/resnet18/color_ablation/
    per_image_results.csv
    breed_accuracy_summary.csv
    experiment_summary.txt
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torchvision import transforms


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from models.resnet18.model import PetResNet18


DATA_DIR = PROJECT_ROOT / "data" / "oxford-iiit-pet"
IMAGE_DIR = DATA_DIR / "images"
ANNOTATION_FILE = DATA_DIR / "annotations" / "trainval.txt"

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "results"
    / "resnet18"
    / "resnet18_official_finetuned_best.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "resnet18"
    / "color_ablation"
)

TARGET_BREEDS = ["Bengal", "Egyptian_Mau"]

IMAGE_SIZE = 224

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# ---------------------------------------------------------
# TRANSFORMS
# ---------------------------------------------------------

rgb_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

grayscale_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])


# ---------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------

def load_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    classes = checkpoint["classes"]

    model = PetResNet18(
        num_classes=len(classes),
        pretrained=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    print(f"Device: {DEVICE}")
    print(f"Classes: {len(classes)}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    return model, classes


# ---------------------------------------------------------
# LOAD VALIDATION RECORDS
# ---------------------------------------------------------

def load_validation_records(classes):

    if not ANNOTATION_FILE.exists():
        raise FileNotFoundError(ANNOTATION_FILE)

    class_lookup = {}

    for index, class_name in enumerate(classes):

        normalized = (
            str(class_name)
            .replace(" ", "_")
            .replace("-", "_")
        )

        class_lookup[normalized] = index

    records = []

    with open(ANNOTATION_FILE, "r") as file:

        for line in file:

            parts = line.strip().split()

            if len(parts) < 4:
                continue

            image_id = parts[0]

            matched_class = None

            for class_name in sorted(
                class_lookup,
                key=len,
                reverse=True
            ):

                if image_id.startswith(class_name + "_"):
                    matched_class = class_name
                    break

            if matched_class is None:
                raise ValueError(
                    f"Cannot identify breed for {image_id}"
                )

            class_index = class_lookup[matched_class]

            image_path = IMAGE_DIR / f"{image_id}.jpg"

            if not image_path.exists():
                continue

            records.append({
                "image_id": image_id,
                "class_name": classes[class_index],
                "class_index": class_index,
                "image_path": image_path
            })

    image_ids = [r["image_id"] for r in records]
    labels = [r["class_index"] for r in records]

    _, validation_ids = train_test_split(
        image_ids,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    validation_set = set(validation_ids)

    validation_records = [
        record
        for record in records
        if record["image_id"] in validation_set
        and record["class_name"] in TARGET_BREEDS
    ]

    return validation_records


# ---------------------------------------------------------
# INFERENCE
# ---------------------------------------------------------

@torch.no_grad()
def predict(model, image_tensor, classes):

    logits = model(
        image_tensor.unsqueeze(0).to(DEVICE)
    )[0]

    probabilities = torch.softmax(
        logits,
        dim=0
    )

    predicted_index = int(
        torch.argmax(probabilities).item()
    )

    return {
        "predicted_class": classes[predicted_index],
        "predicted_probability": float(
            probabilities[predicted_index].item()
        ),
        "logits": logits.detach().cpu().numpy(),
        "probabilities": probabilities.detach().cpu().numpy()
    }


# ---------------------------------------------------------
# MAIN EXPERIMENT
# ---------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model, classes = load_model()

    validation_records = load_validation_records(
        classes
    )

    print(
        f"\nTarget validation images: {len(validation_records)}"
    )

    print("\nBreed counts:")

    for breed in TARGET_BREEDS:

        count = sum(
            r["class_name"] == breed
            for r in validation_records
        )

        print(f"{breed}: {count}")

    class_indices = {
        breed: classes.index(breed)
        for breed in TARGET_BREEDS
    }

    results = []

    for index, record in enumerate(
        validation_records,
        start=1
    ):

        image = Image.open(
            record["image_path"]
        ).convert("RGB")

        rgb_tensor = rgb_transform(image)
        grayscale_tensor = grayscale_transform(image)

        rgb_result = predict(
            model,
            rgb_tensor,
            classes
        )

        grayscale_result = predict(
            model,
            grayscale_tensor,
            classes
        )

        true_class = record["class_name"]
        true_index = record["class_index"]

        rgb_correct = (
            rgb_result["predicted_class"] == true_class
        )

        grayscale_correct = (
            grayscale_result["predicted_class"] == true_class
        )

        rgb_true_probability = float(
            rgb_result["probabilities"][true_index]
        )

        grayscale_true_probability = float(
            grayscale_result["probabilities"][true_index]
        )

        bengal_index = class_indices["Bengal"]
        mau_index = class_indices["Egyptian_Mau"]

        rgb_margin = float(
            rgb_result["logits"][bengal_index]
            - rgb_result["logits"][mau_index]
        )

        grayscale_margin = float(
            grayscale_result["logits"][bengal_index]
            - grayscale_result["logits"][mau_index]
        )

        result = {
            "image_id": record["image_id"],
            "true_class": true_class,

            "rgb_prediction": rgb_result["predicted_class"],
            "rgb_confidence": rgb_result["predicted_probability"],
            "rgb_correct": rgb_correct,
            "rgb_true_class_probability": rgb_true_probability,

            "grayscale_prediction": grayscale_result["predicted_class"],
            "grayscale_confidence": grayscale_result["predicted_probability"],
            "grayscale_correct": grayscale_correct,
            "grayscale_true_class_probability": grayscale_true_probability,

            "prediction_changed": (
                rgb_result["predicted_class"]
                != grayscale_result["predicted_class"]
            ),

            "correctness_changed": (
                rgb_correct != grayscale_correct
            ),

            "rgb_bengal_mau_logit_margin": rgb_margin,
            "grayscale_bengal_mau_logit_margin": grayscale_margin,

            "margin_change": grayscale_margin - rgb_margin,

            "true_class_probability_change": (
                grayscale_true_probability
                - rgb_true_probability
            )
        }

        results.append(result)

        print(
            f"[{index}/{len(validation_records)}] "
            f"{record['image_id']} | "
            f"RGB: {rgb_result['predicted_class']} | "
            f"Gray: {grayscale_result['predicted_class']} | "
            f"Changed: {result['prediction_changed']}"
        )

    # -----------------------------------------------------
    # SAVE PER-IMAGE RESULTS
    # -----------------------------------------------------

    df = pd.DataFrame(results)

    per_image_path = (
        OUTPUT_DIR / "per_image_results.csv"
    )

    df.to_csv(
        per_image_path,
        index=False
    )

    # -----------------------------------------------------
    # BREED-LEVEL ACCURACY
    # -----------------------------------------------------

    summary_rows = []

    for breed in TARGET_BREEDS:

        subset = df[df["true_class"] == breed]

        summary_rows.append({
            "breed": breed,
            "image_count": len(subset),

            "rgb_correct": int(
                subset["rgb_correct"].sum()
            ),

            "grayscale_correct": int(
                subset["grayscale_correct"].sum()
            ),

            "rgb_accuracy": (
                subset["rgb_correct"].mean() * 100
            ),

            "grayscale_accuracy": (
                subset["grayscale_correct"].mean() * 100
            ),

            "accuracy_change_percentage_points": (
                subset["grayscale_correct"].mean()
                - subset["rgb_correct"].mean()
            ) * 100,

            "prediction_changes": int(
                subset["prediction_changed"].sum()
            )
        })

    summary_df = pd.DataFrame(summary_rows)

    summary_path = (
        OUTPUT_DIR / "breed_accuracy_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    # -----------------------------------------------------
    # OVERALL SUMMARY
    # -----------------------------------------------------

    rgb_accuracy = df["rgb_correct"].mean() * 100

    grayscale_accuracy = (
        df["grayscale_correct"].mean() * 100
    )

    prediction_changes = int(
        df["prediction_changed"].sum()
    )

    correctness_changes = int(
        df["correctness_changed"].sum()
    )

    summary_text = f"""
RGB VS GRAYSCALE ABLATION EXPERIMENT
====================================

Total images: {len(df)}

RGB accuracy: {rgb_accuracy:.2f}%
Grayscale accuracy: {grayscale_accuracy:.2f}%

Accuracy change:
{grayscale_accuracy - rgb_accuracy:.2f} percentage points

Predictions changed:
{prediction_changes}/{len(df)}

Correctness changed:
{correctness_changes}/{len(df)}

Interpretation:
This experiment measures the effect of removing colour
information from the input of the existing trained model.

It does not establish that colour is the only feature
used by the model.

Grayscale conversion also changes image statistics and
may create a distribution shift relative to training.
"""

    summary_file = (
        OUTPUT_DIR / "experiment_summary.txt"
    )

    summary_file.write_text(
        summary_text,
        encoding="utf-8"
    )

    # -----------------------------------------------------
    # PRINT RESULTS
    # -----------------------------------------------------

    print("\n" + "=" * 60)
    print("RGB VS GRAYSCALE EXPERIMENT COMPLETED")
    print("=" * 60)

    print(f"\nRGB accuracy: {rgb_accuracy:.2f}%")
    print(f"Grayscale accuracy: {grayscale_accuracy:.2f}%")

    print(
        f"Accuracy change: "
        f"{grayscale_accuracy - rgb_accuracy:+.2f} percentage points"
    )

    print(
        f"Predictions changed: "
        f"{prediction_changes}/{len(df)}"
    )

    print(
        f"Correctness changed: "
        f"{correctness_changes}/{len(df)}"
    )

    print("\nBreed-level results:")
    print(summary_df.to_string(index=False))

    print(f"\nPer-image CSV: {per_image_path}")
    print(f"Breed summary: {summary_path}")
    print(f"Text summary: {summary_file}")


if __name__ == "__main__":
    main()
