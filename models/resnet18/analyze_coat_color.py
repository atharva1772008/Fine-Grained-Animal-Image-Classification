
"""
Bengal vs Egyptian Mau Coat Colour Analysis.

Uses Oxford-IIIT Pet foreground trimaps to measure coat colour
without including background or boundary pixels.

Analyses every Bengal and Egyptian Mau image in the existing
stratified validation split (test_size=0.2, random_state=42).

Outputs:
results/resnet18/coat_color_analysis/
    per_image_color_statistics.csv
    breed_color_summary.csv
    lab_color_distribution.png
    lab_b_distribution.png
    warm_cool_distribution.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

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
    / "coat_color_analysis"
)

BREEDS = ["Bengal", "Egyptian_Mau"]


# ---------------------------------------------------------
# CIELAB CONVERSION
# ---------------------------------------------------------

def rgb_to_lab(rgb):

    """
    Convert an Nx3 array of sRGB values [0,255] to CIELAB.

    Uses D65 reference white and the standard sRGB -> XYZ
    -> CIELAB transformation.
    """

    rgb = np.asarray(rgb, dtype=np.float64) / 255.0

    # Inverse sRGB gamma correction.
    linear = np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4
    )

    # sRGB to XYZ, D65.
    matrix = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041]
    ])

    xyz = linear @ matrix.T

    # Normalize by D65 reference white.
    white = np.array([
        0.95047,
        1.00000,
        1.08883
    ])

    xyz = xyz / white

    delta = 6.0 / 29.0

    def f(t):

        return np.where(
            t > delta ** 3,
            np.cbrt(t),
            t / (3 * delta ** 2) + 4.0 / 29.0
        )

    transformed = f(xyz)

    x = transformed[:, 0]
    y = transformed[:, 1]
    z = transformed[:, 2]

    L = 116 * y - 16
    a = 500 * (x - y)
    b = 200 * (y - z)

    return np.column_stack([L, a, b])


# ---------------------------------------------------------
# RGB TO HSV
# ---------------------------------------------------------

def rgb_to_hsv(rgb):

    """
    Convert Nx3 RGB [0,255] values to HSV.

    Returns:
        H: degrees [0,360)
        S: [0,1]
        V: [0,1]
    """

    values = np.asarray(rgb, dtype=np.float64) / 255.0

    r = values[:, 0]
    g = values[:, 1]
    b = values[:, 2]

    maximum = np.max(values, axis=1)
    minimum = np.min(values, axis=1)

    difference = maximum - minimum

    hue = np.zeros(len(values), dtype=np.float64)

    nonzero = difference > 1e-10

    red_max = nonzero & (maximum == r)
    green_max = nonzero & (maximum == g)
    blue_max = nonzero & (maximum == b)

    hue[red_max] = (
        60 * ((g[red_max] - b[red_max]) / difference[red_max])
    ) % 360

    hue[green_max] = (
        60 * (
            (b[green_max] - r[green_max]) / difference[green_max]
            + 2
        )
    )

    hue[blue_max] = (
        60 * (
            (r[blue_max] - g[blue_max]) / difference[blue_max]
            + 4
        )
    )

    saturation = np.zeros(len(values), dtype=np.float64)

    nonblack = maximum > 1e-10

    saturation[nonblack] = (
        difference[nonblack] / maximum[nonblack]
    )

    value = maximum

    return hue, saturation, value


# ---------------------------------------------------------
# DATASET LOADING
# ---------------------------------------------------------

def load_classes():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    classes = checkpoint["classes"]

    print(f"Checkpoint classes: {len(classes)}")

    return classes


def load_validation_records(classes):

    if not ANNOTATION_FILE.exists():
        raise FileNotFoundError(ANNOTATION_FILE)

    if not TRIMAP_DIR.exists():
        raise FileNotFoundError(TRIMAP_DIR)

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
                    f"Could not identify class: {image_id}"
                )

            class_index = class_lookup[matched_class]

            image_path = IMAGE_DIR / f"{image_id}.jpg"
            trimap_path = TRIMAP_DIR / f"{image_id}.png"

            if not image_path.exists():
                continue

            if not trimap_path.exists():
                continue

            records.append({
                "image_id": image_id,
                "class_index": class_index,
                "class_name": classes[class_index],
                "image_path": image_path,
                "trimap_path": trimap_path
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
        and record["class_name"] in BREEDS
    ]

    return validation_records


# ---------------------------------------------------------
# COAT COLOUR EXTRACTION
# ---------------------------------------------------------

def analyze_image(record):

    image = Image.open(
        record["image_path"]
    ).convert("RGB")

    trimap = Image.open(
        record["trimap_path"]
    )

    image_array = np.asarray(image)
    trimap_array = np.asarray(trimap)

    if trimap_array.ndim == 3:
        trimap_array = trimap_array[:, :, 0]

    if image_array.shape[:2] != trimap_array.shape:
        raise ValueError(
            f"Image and trimap dimensions differ for "
            f"{record['image_id']}: "
            f"{image_array.shape[:2]} vs {trimap_array.shape}"
        )

    # Oxford-IIIT Pet trimap:
    # 1 = foreground
    # 2 = background
    # 3 = boundary
    foreground_mask = trimap_array == 1

    foreground_pixels = image_array[foreground_mask]

    if len(foreground_pixels) < 100:
        raise ValueError(
            f"Insufficient foreground pixels: {record['image_id']}"
        )

    lab = rgb_to_lab(foreground_pixels)

    hue, saturation, value = rgb_to_hsv(
        foreground_pixels
    )

    # Hue is meaningful primarily for sufficiently saturated pixels.
    chromatic_mask = saturation >= 0.15

    if np.sum(chromatic_mask) > 0:

        chromatic_hue = hue[chromatic_mask]

        # Warm hues: red, orange, yellow.
        warm_ratio = np.mean(
            (chromatic_hue <= 60)
            | (chromatic_hue >= 330)
        )

        # Cool hues: cyan and blue.
        cool_ratio = np.mean(
            (chromatic_hue >= 180)
            & (chromatic_hue <= 270)
        )

    else:

        warm_ratio = np.nan
        cool_ratio = np.nan

    # Circular mean for hue.
    hue_radians = np.deg2rad(hue)

    mean_sin = np.mean(np.sin(hue_radians))
    mean_cos = np.mean(np.cos(hue_radians))

    circular_mean_hue = (
        np.rad2deg(
            np.arctan2(mean_sin, mean_cos)
        ) + 360
    ) % 360

    result = {
        "image_id": record["image_id"],
        "breed": record["class_name"],
        "foreground_pixel_count": len(foreground_pixels),

        "lab_L_mean": np.mean(lab[:, 0]),
        "lab_L_median": np.median(lab[:, 0]),

        "lab_a_mean": np.mean(lab[:, 1]),
        "lab_a_median": np.median(lab[:, 1]),

        "lab_b_mean": np.mean(lab[:, 2]),
        "lab_b_median": np.median(lab[:, 2]),

        "lab_chroma_mean": np.mean(
            np.sqrt(lab[:, 1] ** 2 + lab[:, 2] ** 2)
        ),

        "hue_circular_mean": circular_mean_hue,
        "hue_median": np.median(hue),

        "saturation_mean": np.mean(saturation),
        "saturation_median": np.median(saturation),

        "brightness_mean": np.mean(value),

        "warm_pixel_ratio": warm_ratio,
        "cool_pixel_ratio": cool_ratio,

        "foreground_fraction": (
            len(foreground_pixels)
            / (image_array.shape[0] * image_array.shape[1])
        )
    }

    return result


# ---------------------------------------------------------
# BREED-LEVEL SUMMARY
# ---------------------------------------------------------

def create_summary(df):

    features = [
        "lab_L_mean",
        "lab_a_mean",
        "lab_b_mean",
        "lab_chroma_mean",
        "hue_circular_mean",
        "saturation_mean",
        "brightness_mean",
        "warm_pixel_ratio",
        "cool_pixel_ratio"
    ]

    summary_rows = []

    for breed in BREEDS:

        subset = df[df["breed"] == breed]

        for feature in features:

            values = subset[feature].dropna()

            summary_rows.append({
                "breed": breed,
                "feature": feature,
                "image_count": len(values),
                "mean": values.mean(),
                "median": values.median(),
                "std": values.std()
            })

    return pd.DataFrame(summary_rows)


# ---------------------------------------------------------
# VISUALIZATIONS
# ---------------------------------------------------------

def create_visualizations(df):

    # 1. CIELAB a* vs b*.
    fig, ax = plt.subplots(figsize=(9, 7))

    for breed in BREEDS:

        subset = df[df["breed"] == breed]

        ax.scatter(
            subset["lab_a_median"],
            subset["lab_b_median"],
            label=breed,
            alpha=0.75,
            s=55
        )

    ax.axhline(0, linestyle="--", linewidth=0.8)
    ax.axvline(0, linestyle="--", linewidth=0.8)

    ax.set_xlabel("CIELAB a* (green to red)")
    ax.set_ylabel("CIELAB b* (blue to yellow)")

    ax.set_title(
        "Coat Colour Distribution: Bengal vs Egyptian Mau"
    )

    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "lab_color_distribution.png",
        dpi=200
    )

    plt.close(fig)

    # 2. Lab b* distribution.
    fig, ax = plt.subplots(figsize=(9, 6))

    data = [
        df[df["breed"] == breed]["lab_b_median"].dropna()
        for breed in BREEDS
    ]

    ax.boxplot(
        data,
        tick_labels=BREEDS
    )

    ax.set_ylabel("Median CIELAB b*")
    ax.set_title(
        "Yellow-Blue Colour Axis by Breed"
    )

    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "lab_b_distribution.png",
        dpi=200
    )

    plt.close(fig)

    # 3. Warm/cool pixel ratios.
    fig, ax = plt.subplots(figsize=(9, 6))

    data = [
        df[df["breed"] == breed]["warm_pixel_ratio"].dropna()
        for breed in BREEDS
    ]

    ax.boxplot(
        data,
        tick_labels=BREEDS
    )

    ax.set_ylabel("Warm-colour pixel proportion")
    ax.set_title(
        "Warm Hue Proportion in Animal Foreground"
    )

    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "warm_cool_distribution.png",
        dpi=200
    )

    plt.close(fig)


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    classes = load_classes()

    records = load_validation_records(classes)

    print(
        f"\nBengal and Egyptian Mau validation images: {len(records)}"
    )

    print("\nImages per breed:")

    for breed in BREEDS:

        count = sum(
            record["class_name"] == breed
            for record in records
        )

        print(f"{breed}: {count}")

    results = []

    for index, record in enumerate(records, start=1):

        result = analyze_image(record)

        results.append(result)

        print(
            f"[{index}/{len(records)}] "
            f"{record['image_id']} "
            f"({record['class_name']})"
        )

    df = pd.DataFrame(results)

    per_image_path = (
        OUTPUT_DIR / "per_image_color_statistics.csv"
    )

    df.to_csv(
        per_image_path,
        index=False
    )

    summary = create_summary(df)

    summary_path = (
        OUTPUT_DIR / "breed_color_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    create_visualizations(df)

    print("\n" + "=" * 60)
    print("COAT COLOUR ANALYSIS COMPLETED")
    print("=" * 60)

    print(f"Total images: {len(df)}")

    print("\nBreed counts:")
    print(df["breed"].value_counts().to_string())

    print("\nKey colour measurements:")

    print(
        df.groupby("breed")[
            [
                "lab_a_median",
                "lab_b_median",
                "saturation_mean",
                "warm_pixel_ratio",
                "cool_pixel_ratio"
            ]
        ].agg(["mean", "median", "std"]).to_string()
    )

    print(f"\nPer-image results: {per_image_path}")
    print(f"Breed summary: {summary_path}")
    print(f"Visualizations: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
