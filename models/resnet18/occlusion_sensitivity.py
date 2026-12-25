
"""
Occlusion Sensitivity Analysis for ResNet18.

Experiment:
- Five Bengal -> Egyptian Mau validation errors.
- Five correctly classified Bengal validation controls.
- Measures changes in Bengal vs Egyptian Mau logits when image
  regions are occluded.

Uses:
- Existing fine-tuned ResNet18 checkpoint.
- Official Oxford-IIIT Pet trainval annotations.
- Existing stratified 80/20 split (random_state=42).
- ImageNet normalization and 224x224 input resolution.

Outputs:
results/resnet18/occlusion_sensitivity/
    summary.csv
    patch_level_results.csv
    images/
        <image_id>/
            original.png
            occlusion_heatmap.png
            overlay.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import train_test_split
from torchvision import transforms


# ---------------------------------------------------------
# PROJECT PATHS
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
    / "occlusion_sensitivity"
)

IMAGE_OUTPUT_DIR = OUTPUT_DIR / "images"


# ---------------------------------------------------------
# EXPERIMENT CONFIGURATION
# ---------------------------------------------------------

IMAGE_SIZE = 224
PATCH_SIZE = 32
STRIDE = 16

NUM_CONTROL_IMAGES = 5

ERROR_IMAGES = [
    "Bengal_156",
    "Bengal_189",
    "Bengal_166",
    "Bengal_125",
    "Bengal_188",
]

BENGAL_CLASS = "Bengal"
TARGET_CLASS = "Egyptian Mau"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ---------------------------------------------------------
# IMAGE PREPROCESSING
# ---------------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    ),
])


# ---------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------

def load_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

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
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Number of classes: {len(classes)}")

    return model, classes


# ---------------------------------------------------------
# LOAD OFFICIAL VALIDATION IMAGE IDS
# ---------------------------------------------------------

def load_validation_records(classes):

    if not ANNOTATION_FILE.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {ANNOTATION_FILE}"
        )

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

            # Match the longest class prefix.
            matched_class = None

            for class_name in sorted(
                class_lookup.keys(),
                key=len,
                reverse=True
            ):

                if image_id.startswith(class_name + "_"):
                    matched_class = class_name
                    break

            if matched_class is None:
                raise ValueError(
                    f"Could not identify breed for {image_id}"
                )

            class_index = class_lookup[matched_class]

            image_path = IMAGE_DIR / f"{image_id}.jpg"

            if not image_path.exists():
                continue

            records.append({
                "image_id": image_id,
                "class_index": class_index,
                "class_name": classes[class_index],
                "image_path": image_path,
            })

    if not records:
        raise RuntimeError(
            "No images were found in the official dataset."
        )

    image_ids = [record["image_id"] for record in records]
    labels = [record["class_index"] for record in records]

    train_ids, validation_ids = train_test_split(
        image_ids,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    validation_id_set = set(validation_ids)

    validation_records = [
        record
        for record in records
        if record["image_id"] in validation_id_set
    ]

    print(f"Official trainval images: {len(records)}")
    print(f"Validation images: {len(validation_records)}")

    return validation_records


# ---------------------------------------------------------
# CLASS INDEX
# ---------------------------------------------------------

def get_class_index(classes, requested_name):

    normalized_requested = (
        requested_name.lower().replace("_", " ").strip()
    )

    for index, class_name in enumerate(classes):

        normalized_class = (
            str(class_name).lower().replace("_", " ").strip()
        )

        if normalized_class == normalized_requested:
            return index

    raise ValueError(
        f"Class '{requested_name}' not found in checkpoint classes."
    )


# ---------------------------------------------------------
# MODEL LOGITS
# ---------------------------------------------------------

@torch.no_grad()
def get_logits(model, input_tensor):

    logits = model(input_tensor.to(DEVICE))

    return logits[0].detach().cpu().numpy()


# ---------------------------------------------------------
# CREATE OCCLUSION MASK VALUE
# ---------------------------------------------------------

def get_neutral_fill():

    """
    A gray RGB pixel with value 0.5, transformed using ImageNet
    normalization.

    This is approximately neutral in normalized input space.
    """

    values = []

    for mean, std in zip(IMAGENET_MEAN, IMAGENET_STD):

        values.append((0.5 - mean) / std)

    return torch.tensor(
        values,
        dtype=torch.float32
    ).view(3, 1, 1)


# ---------------------------------------------------------
# OCCLUSION SENSITIVITY
# ---------------------------------------------------------

def calculate_occlusion(
    model,
    input_tensor,
    bengal_index,
    egyptian_mau_index
):

    baseline_logits = get_logits(
        model,
        input_tensor
    )

    baseline_bengal = float(
        baseline_logits[bengal_index]
    )

    baseline_mau = float(
        baseline_logits[egyptian_mau_index]
    )

    baseline_margin = baseline_bengal - baseline_mau

    neutral_fill = get_neutral_fill().to(DEVICE)

    _, channels, height, width = input_tensor.shape

    positions = []

    for top in range(
        0,
        height - PATCH_SIZE + 1,
        STRIDE
    ):

        for left in range(
            0,
            width - PATCH_SIZE + 1,
            STRIDE
        ):

            positions.append((top, left))

    occluded_batch = []

    for top, left in positions:

        modified = input_tensor.clone().to(DEVICE)

        modified[
            :,
            :,
            top:top + PATCH_SIZE,
            left:left + PATCH_SIZE
        ] = neutral_fill

        occluded_batch.append(modified)

    occluded_batch = torch.cat(
        occluded_batch,
        dim=0
    )

    # Process in batches to control GPU memory usage.
    all_logits = []

    with torch.no_grad():

        for start in range(0, len(occluded_batch), 32):

            batch = occluded_batch[
                start:start + 32
            ]

            batch_logits = model(batch)

            all_logits.append(
                batch_logits.detach().cpu()
            )

    all_logits = torch.cat(
        all_logits,
        dim=0
    ).numpy()

    grid_height = (
        (height - PATCH_SIZE) // STRIDE
    ) + 1

    grid_width = (
        (width - PATCH_SIZE) // STRIDE
    ) + 1

    sensitivity_grid = np.zeros(
        (grid_height, grid_width),
        dtype=np.float32
    )

    patch_records = []

    for index, (top, left) in enumerate(positions):

        logits = all_logits[index]

        bengal_logit = float(
            logits[bengal_index]
        )

        mau_logit = float(
            logits[egyptian_mau_index]
        )

        occluded_margin = bengal_logit - mau_logit

        margin_change = (
            occluded_margin - baseline_margin
        )

        grid_y = top // STRIDE
        grid_x = left // STRIDE

        sensitivity_grid[grid_y, grid_x] = margin_change

        patch_records.append({
            "patch_top": top,
            "patch_left": left,
            "bengal_logit": bengal_logit,
            "egyptian_mau_logit": mau_logit,
            "occluded_margin": occluded_margin,
            "baseline_margin": baseline_margin,
            "margin_change": margin_change,
        })

    # Upsample patch-level sensitivity to image resolution.
    sensitivity_tensor = torch.tensor(
        sensitivity_grid
    ).unsqueeze(0).unsqueeze(0)

    sensitivity_map = F.interpolate(
        sensitivity_tensor,
        size=(height, width),
        mode="bicubic",
        align_corners=False
    )[0, 0].numpy()

    return {
        "baseline_logits": baseline_logits,
        "baseline_bengal": baseline_bengal,
        "baseline_mau": baseline_mau,
        "baseline_margin": baseline_margin,
        "sensitivity_grid": sensitivity_grid,
        "sensitivity_map": sensitivity_map,
        "patch_records": patch_records,
    }


# ---------------------------------------------------------
# VISUALIZATION
# ---------------------------------------------------------

def save_visualizations(
    image_id,
    image,
    sensitivity_map
):

    output_folder = IMAGE_OUTPUT_DIR / image_id

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    image.save(
        output_folder / "original.png"
    )

    max_abs = float(
        np.max(np.abs(sensitivity_map))
    )

    if max_abs < 1e-8:
        max_abs = 1e-8

    fig, ax = plt.subplots(
        figsize=(8, 8)
    )

    heatmap = ax.imshow(
        sensitivity_map,
        cmap="coolwarm",
        vmin=-max_abs,
        vmax=max_abs
    )

    ax.set_title(
        f"Occlusion Sensitivity: {image_id}"
    )

    ax.axis("off")

    fig.colorbar(
        heatmap,
        ax=ax,
        fraction=0.046,
        pad=0.04,
        label="Change in Bengal - Egyptian Mau logit margin"
    )

    fig.tight_layout()

    fig.savefig(
        output_folder / "occlusion_heatmap.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Overlay
    image_array = np.asarray(image)

    fig, ax = plt.subplots(
        figsize=(8, 8)
    )

    ax.imshow(image_array)

    overlay = ax.imshow(
        sensitivity_map,
        cmap="coolwarm",
        alpha=0.55,
        vmin=-max_abs,
        vmax=max_abs
    )

    ax.set_title(
        f"Occlusion Overlay: {image_id}"
    )

    ax.axis("off")

    fig.colorbar(
        overlay,
        ax=ax,
        fraction=0.046,
        pad=0.04
    )

    fig.tight_layout()

    fig.savefig(
        output_folder / "overlay.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ---------------------------------------------------------
# ANALYZE ONE IMAGE
# ---------------------------------------------------------

def analyze_image(
    record,
    model,
    classes,
    bengal_index,
    mau_index,
    image_type
):

    image_id = record["image_id"]
    image_path = record["image_path"]

    image = Image.open(
        image_path
    ).convert("RGB")

    input_tensor = transform(image).unsqueeze(0)

    result = calculate_occlusion(
        model=model,
        input_tensor=input_tensor,
        bengal_index=bengal_index,
        egyptian_mau_index=mau_index
    )

    baseline_logits = result["baseline_logits"]

    predicted_index = int(
        np.argmax(baseline_logits)
    )

    predicted_class = classes[predicted_index]

    predicted_probability = torch.softmax(
        torch.tensor(baseline_logits),
        dim=0
    )[predicted_index].item()

    save_visualizations(
        image_id,
        image,
        result["sensitivity_map"]
    )

    patch_records = []

    for patch in result["patch_records"]:

        patch_records.append({
            "image_id": image_id,
            "image_type": image_type,
            **patch
        })

    summary = {
        "image_id": image_id,
        "image_type": image_type,
        "true_class": record["class_name"],
        "predicted_class": predicted_class,
        "predicted_probability": predicted_probability,
        "baseline_bengal_logit": result["baseline_bengal"],
        "baseline_egyptian_mau_logit": result["baseline_mau"],
        "baseline_margin": result["baseline_margin"],
        "mean_absolute_margin_change": float(
            np.mean(
                np.abs(result["sensitivity_map"])
            )
        ),
        "minimum_margin_change": float(
            np.min(result["sensitivity_map"])
        ),
        "maximum_margin_change": float(
            np.max(result["sensitivity_map"])
        ),
    }

    print(
        f"{image_id}: "
        f"predicted={predicted_class}, "
        f"confidence={predicted_probability:.4f}, "
        f"margin={result['baseline_margin']:.4f}"
    )

    return summary, patch_records


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="ResNet18 occlusion sensitivity experiment"
    )

    parser.add_argument(
        "--controls",
        type=int,
        default=NUM_CONTROL_IMAGES,
        help="Number of correctly classified Bengal controls"
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    IMAGE_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model, classes = load_model()

    bengal_index = get_class_index(
        classes,
        BENGAL_CLASS
    )

    mau_index = get_class_index(
        classes,
        TARGET_CLASS
    )

    validation_records = load_validation_records(
        classes
    )

    records_by_id = {
        record["image_id"]: record
        for record in validation_records
    }

    # -----------------------------------------------------
    # Confirm the five known error images.
    # -----------------------------------------------------

    error_records = []

    for image_id in ERROR_IMAGES:

        if image_id not in records_by_id:
            raise ValueError(
                f"{image_id} is not present in the "
                "official validation split."
            )

        record = records_by_id[image_id]

        if record["class_name"] != BENGAL_CLASS:
            raise ValueError(
                f"{image_id} is not labelled Bengal."
            )

        error_records.append(record)

    # -----------------------------------------------------
    # Select correctly classified Bengal controls.
    # -----------------------------------------------------

    control_records = []

    for record in validation_records:

        if record["class_name"] != BENGAL_CLASS:
            continue

        image = Image.open(
            record["image_path"]
        ).convert("RGB")

        input_tensor = transform(image).unsqueeze(0)

        logits = get_logits(
            model,
            input_tensor
        )

        prediction = int(
            np.argmax(logits)
        )

        if prediction == bengal_index:

            control_records.append(record)

        if len(control_records) >= args.controls:
            break

    if len(control_records) < args.controls:
        raise RuntimeError(
            "Not enough correctly classified Bengal controls found."
        )

    print("\nSelected error images:")
    for record in error_records:
        print("  ", record["image_id"])

    print("\nSelected correctly classified controls:")
    for record in control_records:
        print("  ", record["image_id"])

    # -----------------------------------------------------
    # Run experiment.
    # -----------------------------------------------------

    summaries = []
    all_patch_records = []

    experiments = (
        [(record, "misclassified") for record in error_records]
        +
        [(record, "correct_control") for record in control_records]
    )

    for record, image_type in experiments:

        summary, patch_records = analyze_image(
            record=record,
            model=model,
            classes=classes,
            bengal_index=bengal_index,
            mau_index=mau_index,
            image_type=image_type
        )

        summaries.append(summary)
        all_patch_records.extend(patch_records)

    # -----------------------------------------------------
    # SAVE RESULTS.
    # -----------------------------------------------------

    summary_df = pd.DataFrame(summaries)

    patch_df = pd.DataFrame(
        all_patch_records
    )

    summary_path = OUTPUT_DIR / "summary.csv"

    patch_path = OUTPUT_DIR / "patch_level_results.csv"

    summary_df.to_csv(
        summary_path,
        index=False
    )

    patch_df.to_csv(
        patch_path,
        index=False
    )

    print("\n" + "=" * 60)
    print("OCCLUSION SENSITIVITY EXPERIMENT COMPLETED")
    print("=" * 60)

    print(f"Images analyzed: {len(summaries)}")
    print(f"Error images: {len(error_records)}")
    print(f"Correct controls: {len(control_records)}")

    print(f"\nSummary CSV: {summary_path}")
    print(f"Patch-level CSV: {patch_path}")
    print(f"Visualizations: {IMAGE_OUTPUT_DIR}")

    print("\nSummary:")
    print(
        summary_df[
            [
                "image_id",
                "image_type",
                "predicted_class",
                "baseline_margin",
                "minimum_margin_change",
                "maximum_margin_change"
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
