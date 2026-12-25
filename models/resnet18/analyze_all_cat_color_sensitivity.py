
"""
All-Cat-Breed Colour Sensitivity Experiment
=============================================

Research question:
Does the colour information in an image influence ResNet18's
fine-grained cat-breed classification performance?

Conditions:
1. Original RGB
2. 75% saturation
3. 50% saturation
4. Grayscale

Experimental controls:
- Existing fine-tuned ResNet18 checkpoint
- Official Oxford-IIIT Pet trainval annotations
- Existing stratified 80/20 split, random_state=42
- 224x224 resolution
- ImageNet normalization
- No retraining

Only validation images belonging to cats are evaluated.
The official test set is not used.

Outputs:
results/resnet18/all_cat_color_sensitivity/
    per_image_results.csv
    breed_condition_summary.csv
    condition_summary.csv
    color_sensitivity_correlations.csv
    experiment_summary.txt
    accuracy_by_condition.png
    margin_change_vs_color.png
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image, ImageEnhance
from sklearn.model_selection import train_test_split
from torchvision import transforms


# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from models.resnet18.model import PetResNet18


DATA_DIR = PROJECT_ROOT / "data" / "oxford-iiit-pet"

IMAGE_DIR = DATA_DIR / "images"

TRIMAP_DIR = DATA_DIR / "annotations" / "trimaps"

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
    / "all_cat_color_sensitivity"
)

IMAGE_SIZE = 224

RANDOM_STATE = 42

TEST_SIZE = 0.20

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# =========================================================
# EXPERIMENT CONDITIONS
# =========================================================

CONDITIONS = [
    "rgb",
    "saturation_75",
    "saturation_50",
    "grayscale"
]

SATURATION_FACTORS = {
    "rgb": 1.0,
    "saturation_75": 0.75,
    "saturation_50": 0.50,
    "grayscale": 0.0
}


# =========================================================
# IMAGE TRANSFORM
# =========================================================

image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])


# =========================================================
# LOAD MODEL
# =========================================================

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
    print(f"Number of classes: {len(classes)}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    return model, classes


# =========================================================
# LOAD ALL ANNOTATION RECORDS
# =========================================================

def load_all_records(classes):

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

            species_id = int(parts[2])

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
                continue

            records.append({
                "image_id": image_id,
                "class_name": matched_class,
                "class_idx": class_lookup[matched_class],
                "species_id": species_id
            })

    if not records:
        raise RuntimeError("No annotation records were loaded.")

    return records


# =========================================================
# REPRODUCE EXISTING STRATIFIED SPLIT
# =========================================================

def load_cat_validation_records(classes):

    records = load_all_records(classes)

    labels = [
        record["class_idx"]
        for record in records
    ]

    train_records, val_records = train_test_split(
        records,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels
    )

    # Oxford-IIIT Pet annotation:
    # species_id = 1 -> cat
    # species_id = 2 -> dog

    cat_records = [
        record
        for record in val_records
        if record["species_id"] == 1
    ]

    print("\nDataset split")
    print("----------------------------")
    print(f"Total trainval images: {len(records)}")
    print(f"Training images: {len(train_records)}")
    print(f"Validation images: {len(val_records)}")
    print(f"Cat validation images: {len(cat_records)}")
    print(
        "Cat breeds:",
        len(set(r["class_name"] for r in cat_records))
    )

    return cat_records


# =========================================================
# RGB TO CIELAB CONVERSION
# =========================================================

def rgb_to_lab(rgb):

    rgb = np.asarray(rgb, dtype=np.float32) / 255.0

    # sRGB gamma correction
    linear = np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4
    )

    matrix = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041]
    ], dtype=np.float32)

    xyz = linear @ matrix.T

    white = np.array(
        [0.95047, 1.00000, 1.08883],
        dtype=np.float32
    )

    xyz = xyz / white

    delta = 6.0 / 29.0

    def f(t):

        return np.where(
            t > delta ** 3,
            np.cbrt(t),
            t / (3 * delta ** 2) + 4 / 29
        )

    fx, fy, fz = np.moveaxis(f(xyz), -1, 0)

    L = 116 * fy - 16
    a = 500 * (fx - fy)
    b = 200 * (fy - fz)

    return np.stack([L, a, b], axis=-1)


# =========================================================
# EXTRACT FOREGROUND COLOUR FEATURES
# =========================================================

def extract_color_features(record):

    image_path = IMAGE_DIR / f"{record['image_id']}.jpg"

    trimap_path = TRIMAP_DIR / f"{record['image_id']}.png"

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    if not trimap_path.exists():
        raise FileNotFoundError(trimap_path)

    image = Image.open(image_path).convert("RGB")

    trimap = np.array(
        Image.open(trimap_path)
    )

    rgb = np.array(image)

    if trimap.shape != rgb.shape[:2]:
        raise ValueError(
            f"Image/trimap size mismatch: {record['image_id']}"
        )

    # Trimap:
    # 1 = foreground
    # 2 = background
    # 3 = boundary
    foreground = trimap == 1

    if foreground.sum() == 0:
        raise ValueError(
            f"No foreground pixels: {record['image_id']}"
        )

    foreground_rgb = rgb[foreground]

    lab = rgb_to_lab(foreground_rgb)

    # HSV saturation using PIL.
    hsv = np.array(
        image.convert("HSV")
    )

    saturation = hsv[:, :, 1][foreground] / 255.0

    L = lab[:, 0]
    a = lab[:, 1]
    b = lab[:, 2]

    chroma = np.sqrt(a ** 2 + b ** 2)

    return {
        "lab_L_median": float(np.median(L)),
        "lab_a_median": float(np.median(a)),
        "lab_b_median": float(np.median(b)),
        "lab_chroma_median": float(np.median(chroma)),
        "lab_b_mean": float(np.mean(b)),
        "saturation_mean": float(np.mean(saturation)),
        "saturation_median": float(np.median(saturation)),
        "foreground_pixel_count": int(foreground.sum())
    }


# =========================================================
# GENERATE COLOUR VARIANTS
# =========================================================

def create_variant(image, condition):

    factor = SATURATION_FACTORS[condition]

    if factor == 0.0:

        return image.convert("L").convert("RGB")

    if factor == 1.0:

        return image.convert("RGB")

    return ImageEnhance.Color(
        image.convert("RGB")
    ).enhance(factor)


# =========================================================
# PREPARE FOUR CONDITIONS AS A BATCH
# =========================================================

def prepare_image_batch(image_path):

    image = Image.open(image_path).convert("RGB")

    tensors = []

    for condition in CONDITIONS:

        variant = create_variant(
            image,
            condition
        )

        tensor = image_transform(variant)

        tensors.append(tensor)

    return torch.stack(tensors)


# =========================================================
# MODEL PREDICTION
# =========================================================

def evaluate_conditions(model, batch, true_class_idx):

    batch = batch.to(DEVICE)

    with torch.inference_mode():

        logits = model(batch)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    results = []

    for index, condition in enumerate(CONDITIONS):

        current_logits = logits[index]

        current_probs = probabilities[index]

        predicted_idx = int(
            torch.argmax(current_probs).item()
        )

        true_probability = float(
            current_probs[true_class_idx].item()
        )

        true_logit = float(
            current_logits[true_class_idx].item()
        )

        other_logits = current_logits.clone()

        other_logits[true_class_idx] = float("-inf")

        strongest_other_logit = float(
            torch.max(other_logits).item()
        )

        # True-class logit minus strongest competing class logit.
        margin = (
            true_logit - strongest_other_logit
        )

        results.append({
            "condition": condition,
            "predicted_idx": predicted_idx,
            "correct": int(
                predicted_idx == true_class_idx
            ),
            "true_probability": true_probability,
            "true_logit": true_logit,
            "strongest_other_logit": strongest_other_logit,
            "true_class_margin": margin
        })

    return results


# =========================================================
# RUN EXPERIMENT
# =========================================================

def run_experiment(model, classes, records):

    rows = []

    print("\nStarting all-cat colour sensitivity experiment.")
    print("-----------------------------------------------")

    for image_number, record in enumerate(records, start=1):

        image_id = record["image_id"]

        image_path = IMAGE_DIR / f"{image_id}.jpg"

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        features = extract_color_features(record)

        batch = prepare_image_batch(image_path)

        predictions = evaluate_conditions(
            model,
            batch,
            record["class_idx"]
        )

        rgb_margin = None

        for result in predictions:

            if result["condition"] == "rgb":
                rgb_margin = result["true_class_margin"]
                break

        for result in predictions:

            row = {
                "image_id": image_id,
                "breed": record["class_name"],
                "true_class_idx": record["class_idx"],
                "condition": result["condition"],
                "predicted_breed": classes[
                    result["predicted_idx"]
                ],
                "correct": result["correct"],
                "true_probability": result["true_probability"],
                "true_logit": result["true_logit"],
                "strongest_other_logit": result[
                    "strongest_other_logit"
                ],
                "true_class_margin": result[
                    "true_class_margin"
                ],
                "margin_change_vs_rgb": (
                    result["true_class_margin"] - rgb_margin
                )
            }

            row.update(features)

            rows.append(row)

        if image_number % 10 == 0 or image_number == len(records):

            print(
                f"Processed {image_number}/{len(records)} "
                f"cat images"
            )

    return pd.DataFrame(rows)


# =========================================================
# SUMMARIES
# =========================================================

def create_summaries(df):

    # Breed-wise performance under each condition.
    breed_summary = (
        df.groupby(["breed", "condition"])
        .agg(
            images=("image_id", "nunique"),
            correct=("correct", "sum"),
            accuracy=("correct", "mean"),
            mean_true_probability=("true_probability", "mean"),
            mean_margin=("true_class_margin", "mean"),
            mean_margin_change=("margin_change_vs_rgb", "mean")
        )
        .reset_index()
    )

    # Overall condition performance.
    condition_summary = (
        df.groupby("condition")
        .agg(
            images=("image_id", "nunique"),
            accuracy=("correct", "mean"),
            mean_true_probability=("true_probability", "mean"),
            mean_margin=("true_class_margin", "mean"),
            mean_margin_change=("margin_change_vs_rgb", "mean")
        )
        .reset_index()
    )

    return breed_summary, condition_summary


# =========================================================
# COLOUR-PERFORMANCE CORRELATIONS
# =========================================================

def create_correlations(df):

    feature_columns = [
        "lab_L_median",
        "lab_a_median",
        "lab_b_median",
        "lab_chroma_median",
        "saturation_mean",
        "saturation_median"
    ]

    results = []

    for condition in CONDITIONS:

        subset = df[
            df["condition"] == condition
        ].copy()

        for feature in feature_columns:

            # Raw correlation across all cat images.
            raw_margin_corr = subset[
                [feature, "margin_change_vs_rgb"]
            ].corr(method="spearman").iloc[0, 1]

            raw_correct_corr = subset[
                [feature, "correct"]
            ].corr(method="spearman").iloc[0, 1]

            # Remove breed-level means to reduce confounding
            # caused by differences between breeds.
            feature_centered = (
                subset[feature]
                - subset.groupby("breed")[feature].transform("mean")
            )

            margin_centered = (
                subset["margin_change_vs_rgb"]
                - subset.groupby("breed")[
                    "margin_change_vs_rgb"
                ].transform("mean")
            )

            correct_centered = (
                subset["correct"]
                - subset.groupby("breed")[
                    "correct"
                ].transform("mean")
            )

            within_breed_margin_corr = pd.DataFrame({
                "feature": feature_centered,
                "outcome": margin_centered
            }).corr(method="spearman").iloc[0, 1]

            within_breed_correct_corr = pd.DataFrame({
                "feature": feature_centered,
                "outcome": correct_centered
            }).corr(method="spearman").iloc[0, 1]

            results.append({
                "condition": condition,
                "color_feature": feature,
                "raw_spearman_margin_change": raw_margin_corr,
                "raw_spearman_correctness": raw_correct_corr,
                "within_breed_spearman_margin_change": (
                    within_breed_margin_corr
                ),
                "within_breed_spearman_correctness": (
                    within_breed_correct_corr
                )
            })

    return pd.DataFrame(results)


# =========================================================
# PLOTS
# =========================================================

def create_plots(df, condition_summary):

    import matplotlib.pyplot as plt

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Accuracy comparison.
    plt.figure(figsize=(9, 5))

    plt.bar(
        condition_summary["condition"],
        condition_summary["accuracy"] * 100
    )

    plt.ylabel("Validation accuracy (%)")
    plt.xlabel("Input condition")
    plt.title("Cat-Breed Accuracy Under Colour Transformations")

    plt.ylim(0, 100)
    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "accuracy_by_condition.png",
        dpi=300
    )

    plt.close()

    # Colour feature vs margin sensitivity.
    subset = df[
        df["condition"].isin([
            "saturation_75",
            "saturation_50",
            "grayscale"
        ])
    ]

    plt.figure(figsize=(9, 6))

    for condition in [
        "saturation_75",
        "saturation_50",
        "grayscale"
    ]:

        condition_data = subset[
            subset["condition"] == condition
        ]

        plt.scatter(
            condition_data["lab_b_median"],
            condition_data["margin_change_vs_rgb"],
            label=condition,
            alpha=0.65
        )

    plt.axhline(0, linestyle="--")

    plt.xlabel("Foreground median CIELAB b*")
    plt.ylabel("Change in true-class margin vs RGB")
    plt.title("Coat Colour and Classification Sensitivity")

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "margin_change_vs_color.png",
        dpi=300
    )

    plt.close()


# =========================================================
# WRITE EXPERIMENT SUMMARY
# =========================================================

def write_experiment_summary(
    df,
    breed_summary,
    condition_summary,
    records
):

    summary_path = (
        OUTPUT_DIR / "experiment_summary.txt"
    )

    with open(summary_path, "w") as file:

        file.write(
            "ALL-CAT-BREED COLOUR SENSITIVITY EXPERIMENT\n"
        )

        file.write("=" * 55 + "\n\n")

        file.write(
            f"Cat validation images: {len(records)}\n"
        )

        file.write(
            f"Cat breeds: {df['breed'].nunique()}\n"
        )

        file.write(
            f"Conditions: {', '.join(CONDITIONS)}\n\n"
        )

        file.write("OVERALL CONDITION SUMMARY\n")
        file.write("-" * 55 + "\n")

        file.write(
            condition_summary.to_string(index=False)
        )

        file.write("\n\nBREED-WISE SUMMARY\n")
        file.write("-" * 55 + "\n")

        file.write(
            breed_summary.to_string(index=False)
        )

        file.write("\n\nMETHODOLOGICAL NOTES\n")
        file.write("-" * 55 + "\n")

        file.write(
            "1. No model retraining was performed.\n"
        )

        file.write(
            "2. The same checkpoint was used for every condition.\n"
        )

        file.write(
            "3. Colour features were measured on trimap foreground "
            "pixels (label 1).\n"
        )

        file.write(
            "4. Saturation transformations use PIL's Color enhancer. "
            "They blend the image toward grayscale and approximately "
            "preserve luminance; they are not physically calibrated "
            "lighting transformations.\n"
        )

        file.write(
            "5. Grayscale and saturation transformations create "
            "distribution shifts relative to the RGB training data.\n"
        )

        file.write(
            "6. Colour-performance correlations are exploratory, "
            "not causal evidence.\n"
        )

        file.write(
            "7. Foreground trimaps include the whole animal, not "
            "exclusively fur pixels.\n"
        )

        file.write(
            "8. The official test set was not used.\n"
        )


# =========================================================
# MAIN
# =========================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model, classes = load_model()

    records = load_cat_validation_records(classes)

    df = run_experiment(
        model,
        classes,
        records
    )

    breed_summary, condition_summary = create_summaries(df)

    correlations = create_correlations(df)

    # Save results.
    df.to_csv(
        OUTPUT_DIR / "per_image_results.csv",
        index=False
    )

    breed_summary.to_csv(
        OUTPUT_DIR / "breed_condition_summary.csv",
        index=False
    )

    condition_summary.to_csv(
        OUTPUT_DIR / "condition_summary.csv",
        index=False
    )

    correlations.to_csv(
        OUTPUT_DIR / "color_sensitivity_correlations.csv",
        index=False
    )

    create_plots(
        df,
        condition_summary
    )

    write_experiment_summary(
        df,
        breed_summary,
        condition_summary,
        records
    )

    print("\nEXPERIMENT COMPLETE")
    print("=" * 55)

    print("\nOverall condition summary:")
    print(
        condition_summary.to_string(index=False)
    )

    print("\nBreed-wise summary:")
    print(
        breed_summary.to_string(index=False)
    )

    print("\nResults saved to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
