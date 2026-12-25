
"""
Spatial Colour Distribution vs Classification Sensitivity
===========================================================

Research question:
Does spatial colour distribution explain grayscale sensitivity
better than global foreground colour statistics?

Dataset:
- Existing 238 cat validation images
- 12 cat breeds
- Existing ResNet18 predictions
- Existing Oxford-IIIT Pet trimaps

Foreground:
- Trimap label 1 only
- Background (2) and boundary (3) excluded

Spatial representation:
- Bounding box of foreground pixels
- 4x4 grid over the bounding box
- Statistics calculated only from foreground pixels
- Empty cells represented as NaN

No model training or inference is performed.

Primary outcome:
    grayscale true-class margin - RGB true-class margin

Negative values:
    Grayscale reduces the true-class margin.

Outputs:
results/resnet18/spatial_color_relationship/
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image

from scipy.stats import spearmanr


# =========================================================
# PATHS AND SETTINGS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "oxford-iiit-pet"

IMAGE_DIR = DATA_DIR / "images"

TRIMAP_DIR = DATA_DIR / "annotations" / "trimaps"

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "resnet18"
    / "all_cat_color_sensitivity"
    / "per_image_results.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "resnet18"
    / "spatial_color_relationship"
)

GRID_SIZE = 4

N_PERMUTATIONS = 5000

N_BOOTSTRAPS = 2000

RANDOM_STATE = 42

EPSILON = 1e-12

rng = np.random.default_rng(RANDOM_STATE)


# =========================================================
# RGB TO CIELAB
# Same conversion convention as previous experiment
# =========================================================

def rgb_to_lab(rgb):

    rgb = np.asarray(rgb, dtype=np.float32) / 255.0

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
# ENTROPY
# =========================================================

def calculate_entropy(values, bins=16):

    values = np.asarray(values)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    counts, _ = np.histogram(
        values,
        bins=bins
    )

    probabilities = counts[counts > 0] / len(values)

    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    return float(entropy)


# =========================================================
# LOAD IMAGE AND FOREGROUND MASK
# =========================================================

def load_image_and_foreground(image_id):

    image_path = IMAGE_DIR / f"{image_id}.jpg"

    trimap_path = TRIMAP_DIR / f"{image_id}.png"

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
            f"Image/trimap size mismatch: {image_id}"
        )

    # Oxford-IIIT Pet trimap:
    # 1 = foreground
    # 2 = background
    # 3 = boundary

    foreground = trimap == 1

    if foreground.sum() == 0:

        raise ValueError(
            f"No foreground pixels: {image_id}"
        )

    return rgb, foreground


# =========================================================
# EXTRACT GLOBAL AND SPATIAL COLOUR FEATURES
# =========================================================

def extract_spatial_features(image_id):

    rgb, foreground = load_image_and_foreground(
        image_id
    )

    height, width = foreground.shape

    ys, xs = np.where(foreground)

    y_min, y_max = ys.min(), ys.max() + 1
    x_min, x_max = xs.min(), xs.max() + 1

    rgb_crop = rgb[y_min:y_max, x_min:x_max]

    mask_crop = foreground[y_min:y_max, x_min:x_max]

    crop_height, crop_width = mask_crop.shape

    lab = rgb_to_lab(rgb_crop)

    hsv = np.array(
        Image.fromarray(rgb).convert("HSV")
    )

    saturation = hsv[:, :, 1].astype(
        np.float32
    ) / 255.0

    saturation_crop = saturation[
        y_min:y_max,
        x_min:x_max
    ]

    L = lab[:, :, 0]
    a = lab[:, :, 1]
    b = lab[:, :, 2]

    chroma = np.sqrt(a ** 2 + b ** 2)

    # Only foreground pixels are used.
    foreground_L = L[mask_crop]
    foreground_a = a[mask_crop]
    foreground_b = b[mask_crop]
    foreground_chroma = chroma[mask_crop]
    foreground_saturation = saturation_crop[mask_crop]

    features = {
        "foreground_pixel_count": int(mask_crop.sum()),

        "global_L_std": float(np.std(foreground_L)),
        "global_a_std": float(np.std(foreground_a)),
        "global_b_std": float(np.std(foreground_b)),
        "global_chroma_std": float(np.std(foreground_chroma)),
        "global_saturation_std": float(
            np.std(foreground_saturation)
        ),

        "global_L_entropy": calculate_entropy(foreground_L),
        "global_a_entropy": calculate_entropy(foreground_a),
        "global_b_entropy": calculate_entropy(foreground_b),
        "global_chroma_entropy": calculate_entropy(
            foreground_chroma
        ),
        "global_saturation_entropy": calculate_entropy(
            foreground_saturation
        )
    }

    # -----------------------------------------------------
    # Spatial grid
    # -----------------------------------------------------

    regional_values = {
        "L": [],
        "b": [],
        "chroma": [],
        "saturation": []
    }

    for row in range(GRID_SIZE):

        y_start = int(row * crop_height / GRID_SIZE)
        y_end = int((row + 1) * crop_height / GRID_SIZE)

        for col in range(GRID_SIZE):

            x_start = int(col * crop_width / GRID_SIZE)
            x_end = int((col + 1) * crop_width / GRID_SIZE)

            cell_mask = mask_crop[
                y_start:y_end,
                x_start:x_end
            ]

            cell_L = L[
                y_start:y_end,
                x_start:x_end
            ][cell_mask]

            cell_b = b[
                y_start:y_end,
                x_start:x_end
            ][cell_mask]

            cell_chroma = chroma[
                y_start:y_end,
                x_start:x_end
            ][cell_mask]

            cell_saturation = saturation_crop[
                y_start:y_end,
                x_start:x_end
            ][cell_mask]

            prefix = f"r{row}_c{col}"

            features[f"{prefix}_pixel_count"] = int(
                cell_mask.sum()
            )

            if cell_mask.sum() == 0:

                for name in [
                    "L_mean",
                    "b_mean",
                    "chroma_mean",
                    "saturation_mean"
                ]:

                    features[f"{prefix}_{name}"] = np.nan

                continue

            values = {
                "L": cell_L,
                "b": cell_b,
                "chroma": cell_chroma,
                "saturation": cell_saturation
            }

            for name, array in values.items():

                mean_value = float(np.mean(array))

                features[
                    f"{prefix}_{name}_mean"
                ] = mean_value

                regional_values[name].append(
                    mean_value
                )

    # -----------------------------------------------------
    # Spatial heterogeneity
    # -----------------------------------------------------

    for name, values in regional_values.items():

        values = np.asarray(
            values,
            dtype=np.float64
        )

        if len(values) == 0:

            features[f"spatial_{name}_std"] = np.nan
            features[f"spatial_{name}_range"] = np.nan

        else:

            features[f"spatial_{name}_std"] = float(
                np.std(values)
            )

            features[f"spatial_{name}_range"] = float(
                np.max(values) - np.min(values)
            )

    features["occupied_grid_cells"] = len(
        regional_values["L"]
    )

    return features


# =========================================================
# LOAD EXISTING MODEL RESULTS
# =========================================================

def load_prediction_data():

    if not INPUT_FILE.exists():

        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    required = [
        "image_id",
        "breed",
        "condition",
        "correct",
        "true_class_margin"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns: {missing}"
        )

    if df.duplicated(
        subset=["image_id", "condition"]
    ).any():

        raise ValueError(
            "Duplicate image-condition records."
        )

    margin = df.pivot(
        index="image_id",
        columns="condition",
        values="true_class_margin"
    )

    correctness = df.pivot(
        index="image_id",
        columns="condition",
        values="correct"
    )

    metadata = (
        df[df["condition"] == "rgb"]
        [["image_id", "breed"]]
        .drop_duplicates("image_id")
        .set_index("image_id")
    )

    required_conditions = ["rgb", "grayscale"]

    for condition in required_conditions:

        if condition not in margin.columns:

            raise ValueError(
                f"Missing prediction condition: {condition}"
            )

    result = metadata.copy()

    result["grayscale_margin_change"] = (
        margin["grayscale"] - margin["rgb"]
    )

    result["grayscale_accuracy_change"] = (
        correctness["grayscale"].astype(float)
        - correctness["rgb"].astype(float)
    )

    result = result.reset_index()

    print(f"Prediction images: {len(result)}")
    print(f"Breeds: {result['breed'].nunique()}")

    return result


# =========================================================
# EXTRACT FEATURES FOR ALL IMAGES
# =========================================================

def build_feature_dataset(predictions):

    rows = []

    print("\nExtracting spatial colour features...")

    for index, record in predictions.iterrows():

        image_id = record["image_id"]

        features = extract_spatial_features(
            image_id
        )

        row = {
            "image_id": image_id,
            "breed": record["breed"],
            **features
        }

        rows.append(row)

        if (index + 1) % 25 == 0:

            print(
                f"Processed {index + 1}/{len(predictions)}"
            )

    feature_df = pd.DataFrame(rows)

    merged = predictions.merge(
        feature_df,
        on=["image_id", "breed"],
        how="inner",
        validate="one_to_one"
    )

    if len(merged) != len(predictions):

        raise ValueError(
            "Feature/prediction merge lost images."
        )

    print(f"\nFeature extraction complete: {len(merged)} images")

    return merged


# =========================================================
# FEATURE SELECTION
# =========================================================

def get_feature_columns(df):

    excluded = {
        "image_id",
        "breed",
        "grayscale_margin_change",
        "grayscale_accuracy_change"
    }

    excluded_prefixes = (
        "r0_c0_pixel_count",
        "r0_c1_pixel_count",
        "r0_c2_pixel_count",
        "r0_c3_pixel_count"
    )

    columns = []

    for column in df.columns:

        if column in excluded:
            continue

        if column.endswith("_pixel_count"):
            continue

        if column == "occupied_grid_cells":
            continue

        if column.startswith("r") and "_c" in column:

            # Keep regional means only.
            if not column.endswith("_mean"):
                continue

        if column.startswith(excluded_prefixes):
            continue

        if pd.api.types.is_numeric_dtype(df[column]):

            columns.append(column)

    return columns


# =========================================================
# BENJAMINI-HOCHBERG CORRECTION
# =========================================================

def benjamini_hochberg(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float
    )

    n = len(p_values)

    order = np.argsort(p_values)

    ranked = p_values[order]

    adjusted = ranked * n / np.arange(1, n + 1)

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.clip(adjusted, 0, 1)

    result = np.empty(n)

    result[order] = adjusted

    return result


# =========================================================
# WITHIN-BREED SPEARMAN CORRELATION
# =========================================================

def within_breed_spearman(df, feature, outcome):

    correlations = []

    for breed, group in df.groupby("breed"):

        subset = group[
            [feature, outcome]
        ].dropna()

        if len(subset) < 4:
            continue

        if subset[feature].nunique() < 2:
            continue

        if subset[outcome].nunique() < 2:
            continue

        corr = spearmanr(
            subset[feature],
            subset[outcome]
        ).statistic

        if np.isfinite(corr):

            correlations.append(
                (len(subset), corr)
            )

    if len(correlations) == 0:
        return np.nan

    # Weighted mean of breed-specific correlations.
    weights = np.array(
        [item[0] for item in correlations],
        dtype=float
    )

    values = np.array(
        [item[1] for item in correlations],
        dtype=float
    )

    return float(
        np.average(values, weights=weights)
    )


# =========================================================
# WITHIN-BREED PERMUTATION TEST
# =========================================================

def within_breed_permutation_test(
    df,
    feature,
    outcome,
    observed,
    permutations=N_PERMUTATIONS
):

    if not np.isfinite(observed):
        return np.nan

    groups = []

    for _, group in df.groupby("breed"):

        subset = group[
            [feature, outcome]
        ].dropna()

        if len(subset) < 4:
            continue

        if subset[feature].nunique() < 2:
            continue

        if subset[outcome].nunique() < 2:
            continue

        groups.append(
            (
                subset[feature].to_numpy(),
                subset[outcome].to_numpy()
            )
        )

    if not groups:
        return np.nan

    extreme = 0

    for _ in range(permutations):

        permuted_groups = []

        for x, y in groups:

            shuffled_x = rng.permutation(x)

            permuted_groups.append(
                (
                    shuffled_x,
                    y
                )
            )

        weights = []
        correlations = []

        for x, y in permuted_groups:

            corr = spearmanr(
                x,
                y
            ).statistic

            if np.isfinite(corr):

                weights.append(len(x))
                correlations.append(corr)

        if not correlations:
            continue

        permuted_statistic = np.average(
            correlations,
            weights=weights
        )

        if abs(permuted_statistic) >= abs(observed):
            extreme += 1

    return (extreme + 1) / (permutations + 1)


# =========================================================
# STRATIFIED BOOTSTRAP CONFIDENCE INTERVAL
# =========================================================

def within_breed_bootstrap_ci(
    df,
    feature,
    outcome,
    bootstraps=N_BOOTSTRAPS
):

    groups = []

    for _, group in df.groupby("breed"):

        subset = group[
            [feature, outcome]
        ].dropna()

        if len(subset) < 4:
            continue

        if subset[feature].nunique() < 2:
            continue

        if subset[outcome].nunique() < 2:
            continue

        groups.append(subset)

    if not groups:
        return np.nan, np.nan

    estimates = []

    for _ in range(bootstraps):

        correlations = []
        weights = []

        for group in groups:

            sampled = group.iloc[
                rng.integers(
                    0,
                    len(group),
                    size=len(group)
                )
            ]

            if (
                sampled[feature].nunique() < 2
                or sampled[outcome].nunique() < 2
            ):
                continue

            corr = spearmanr(
                sampled[feature],
                sampled[outcome]
            ).statistic

            if np.isfinite(corr):

                correlations.append(corr)
                weights.append(len(sampled))

        if correlations:

            estimates.append(
                np.average(
                    correlations,
                    weights=weights
                )
            )

    if len(estimates) < 100:

        return np.nan, np.nan

    lower, upper = np.percentile(
        estimates,
        [2.5, 97.5]
    )

    return float(lower), float(upper)


# =========================================================
# RUN CORRELATION ANALYSIS
# =========================================================

def run_correlation_analysis(df):

    features = get_feature_columns(df)

    outcomes = [
        "grayscale_margin_change",
        "grayscale_accuracy_change"
    ]

    results = []

    total = len(features) * len(outcomes)

    counter = 0

    print(
        f"\nAnalysing {len(features)} features "
        f"against {len(outcomes)} outcomes."
    )

    for outcome in outcomes:

        for feature in features:

            counter += 1

            print(
                f"Analysis {counter}/{total}: "
                f"{feature} vs {outcome}"
            )

            subset = df[
                [feature, outcome, "breed"]
            ].dropna()

            raw_corr = spearmanr(
                subset[feature],
                subset[outcome]
            ).statistic if len(subset) >= 4 else np.nan

            within_corr = within_breed_spearman(
                df,
                feature,
                outcome
            )

            permutation_p = within_breed_permutation_test(
                df,
                feature,
                outcome,
                within_corr
            )

            ci_lower, ci_upper = within_breed_bootstrap_ci(
                df,
                feature,
                outcome
            )

            results.append({

                "feature": feature,
                "outcome": outcome,

                "images": len(subset),

                "raw_spearman": raw_corr,

                "within_breed_spearman": within_corr,

                "within_breed_permutation_p": permutation_p,

                "bootstrap_ci_lower": ci_lower,

                "bootstrap_ci_upper": ci_upper

            })

    result_df = pd.DataFrame(results)

    result_df["adjusted_p_value"] = np.nan

    for outcome in outcomes:

        mask = result_df["outcome"] == outcome

        valid = result_df.loc[
            mask,
            "within_breed_permutation_p"
        ].notna()

        indices = result_df.loc[
            mask
        ].index[valid]

        if len(indices):

            result_df.loc[
                indices,
                "adjusted_p_value"
            ] = benjamini_hochberg(
                result_df.loc[
                    indices,
                    "within_breed_permutation_p"
                ].to_numpy()
            )

    return result_df


# =========================================================
# REGIONAL CORRELATION MATRICES
# =========================================================

def create_regional_correlation_matrix(
    correlation_df,
    feature_name,
    outcome
):

    matrix = np.full(
        (GRID_SIZE, GRID_SIZE),
        np.nan
    )

    for row in range(GRID_SIZE):

        for col in range(GRID_SIZE):

            feature = (
                f"r{row}_c{col}_{feature_name}_mean"
            )

            match = correlation_df[
                (correlation_df["feature"] == feature)
                & (correlation_df["outcome"] == outcome)
            ]

            if len(match):

                matrix[row, col] = match.iloc[0][
                    "within_breed_spearman"
                ]

    return matrix


# =========================================================
# VISUALIZATIONS
# =========================================================

def create_plots(df, correlation_df):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # -----------------------------------------------------
    # Top correlations
    # -----------------------------------------------------

    margin_results = correlation_df[
        correlation_df["outcome"] == "grayscale_margin_change"
    ].copy()

    margin_results = margin_results.dropna(
        subset=["within_breed_spearman"]
    )

    margin_results["absolute_correlation"] = (
        margin_results["within_breed_spearman"].abs()
    )

    top = margin_results.nlargest(
        15,
        "absolute_correlation"
    ).sort_values(
        "within_breed_spearman"
    )

    if len(top):

        plt.figure(figsize=(10, 7))

        plt.barh(
            top["feature"],
            top["within_breed_spearman"]
        )

        plt.axvline(
            0,
            linestyle="--",
            linewidth=1
        )

        plt.xlabel(
            "Within-breed Spearman correlation"
        )

        plt.title(
            "Top Spatial Colour Feature Associations"
        )

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "top_spatial_correlations.png",
            dpi=300
        )

        plt.close()

    # -----------------------------------------------------
    # Regional correlation heatmaps
    # -----------------------------------------------------

    regional_features = [
        "L",
        "b",
        "chroma",
        "saturation"
    ]

    for feature_name in regional_features:

        matrix = create_regional_correlation_matrix(
            correlation_df,
            feature_name,
            "grayscale_margin_change"
        )

        plt.figure(figsize=(7, 6))

        image = plt.imshow(
            matrix,
            cmap="coolwarm",
            vmin=-1,
            vmax=1
        )

        plt.colorbar(
            image,
            label="Within-breed Spearman correlation"
        )

        plt.xticks(range(GRID_SIZE))
        plt.yticks(range(GRID_SIZE))

        plt.xlabel("Bounding-box grid column")
        plt.ylabel("Bounding-box grid row")

        plt.title(
            f"Regional {feature_name} vs Grayscale Margin Change"
        )

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR
            / f"regional_{feature_name}_correlation.png",
            dpi=300
        )

        plt.close()

    # -----------------------------------------------------
    # Scatter plot for strongest association
    # -----------------------------------------------------

    if len(top):

        strongest = top.iloc[-1]["feature"]

        plt.figure(figsize=(8, 6))

        for breed, group in df.groupby("breed"):

            plt.scatter(
                group[strongest],
                group["grayscale_margin_change"],
                label=breed,
                alpha=0.7
            )

        plt.axhline(
            0,
            linestyle="--"
        )

        plt.xlabel(strongest)

        plt.ylabel(
            "Grayscale margin change vs RGB"
        )

        plt.title(
            f"{strongest} and Classification Sensitivity"
        )

        plt.legend(
            fontsize=7,
            bbox_to_anchor=(1.02, 1),
            loc="upper left"
        )

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "strongest_feature_scatter.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


# =========================================================
# MAIN
# =========================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("SPATIAL COLOUR RELATIONSHIP ANALYSIS")
    print("=" * 65)

    predictions = load_prediction_data()

    df = build_feature_dataset(
        predictions
    )

    feature_file = (
        OUTPUT_DIR / "spatial_feature_dataset.csv"
    )

    df.to_csv(
        feature_file,
        index=False
    )

    print(
        f"\nSaved spatial features: {feature_file}"
    )

    correlation_df = run_correlation_analysis(
        df
    )

    correlation_file = (
        OUTPUT_DIR / "spatial_color_correlations.csv"
    )

    correlation_df.to_csv(
        correlation_file,
        index=False
    )

    print("\nTOP WITHIN-BREED ASSOCIATIONS")
    print("=" * 65)

    print(
        correlation_df[
            correlation_df["outcome"] == "grayscale_margin_change"
        ]
        .assign(
            abs_corr=lambda x: x[
                "within_breed_spearman"
            ].abs()
        )
        .sort_values(
            "abs_corr",
            ascending=False
        )
        [[
            "feature",
            "within_breed_spearman",
            "within_breed_permutation_p",
            "adjusted_p_value",
            "bootstrap_ci_lower",
            "bootstrap_ci_upper"
        ]]
        .head(20)
        .to_string(index=False)
    )

    create_plots(
        df,
        correlation_df
    )

    summary_path = (
        OUTPUT_DIR / "experiment_summary.txt"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "SPATIAL COLOUR RELATIONSHIP ANALYSIS\n"
        )

        file.write("=" * 55 + "\n\n")

        file.write(
            f"Images analysed: {len(df)}\n"
        )

        file.write(
            f"Breeds: {df['breed'].nunique()}\n"
        )

        file.write(
            f"Grid: {GRID_SIZE}x{GRID_SIZE}\n"
        )

        file.write(
            "Foreground: Oxford-IIIT Pet trimap label 1 only\n"
        )

        file.write(
            "Boundary and background pixels excluded\n"
        )

        file.write(
            "No model training or inference performed\n"
        )

        file.write(
            "Primary outcome: grayscale margin - RGB margin\n\n"
        )

        file.write(
            "Interpretation:\n"
        )

        file.write(
            "Negative margin changes indicate that grayscale "
            "reduced the true-class margin.\n"
        )

        file.write(
            "Positive margin changes indicate improvement "
            "under grayscale.\n\n"
        )

        file.write(
            "Statistical analysis uses breed-stratified "
            "permutation tests and bootstrap confidence intervals.\n"
        )

        file.write(
            "P-values are adjusted separately for each outcome "
            "using Benjamini-Hochberg correction.\n\n"
        )

        file.write(
            "Limitations:\n"
        )

        file.write(
            "1. Only 238 validation images across 12 breeds.\n"
        )

        file.write(
            "2. The grid is relative to the foreground bounding box, "
            "not anatomical body regions.\n"
        )

        file.write(
            "3. Foreground includes the whole animal, not only fur.\n"
        )

        file.write(
            "4. Correlation does not establish causation.\n"
        )

        file.write(
            "5. Multiple regional tests require cautious interpretation.\n"
        )

        file.write(
            "6. The official test set was not used.\n"
        )

    print("\nAnalysis complete.")

    print(f"Results directory: {OUTPUT_DIR}")


if __name__ == "__main__":

    main()
