
"""
Coat Colour vs Classification Sensitivity
==========================================

Research question:
Do measured coat-colour characteristics predict how much a
fine-grained cat classifier depends on colour information?

Input:
results/resnet18/all_cat_color_sensitivity/per_image_results.csv

Primary outcome:
    grayscale true-class margin - RGB true-class margin

Negative values:
    Removing colour hurts the classifier.

Positive values:
    Removing colour improves the classifier.

Analysis:
1. Overall colour-feature correlations.
2. Within-breed correlations to control breed-level differences.
3. Within-breed permutation tests.
4. Stratified bootstrap confidence intervals.
5. Colour-feature tercile comparisons.
6. Paired McNemar tests for classification correctness.

No model training or inference is performed.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import (
    spearmanr,
    binomtest
)

import matplotlib.pyplot as plt


# =========================================================
# PATHS AND SETTINGS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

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
    / "coat_color_relationship"
)

RANDOM_STATE = 42

N_PERMUTATIONS = 10000

N_BOOTSTRAPS = 3000

CONDITIONS = [
    "rgb",
    "saturation_75",
    "saturation_50",
    "grayscale"
]

COLOR_FEATURES = [
    "lab_L_median",
    "lab_a_median",
    "lab_b_median",
    "lab_chroma_median",
    "saturation_mean",
    "saturation_median"
]

OUTCOMES = [
    "grayscale_margin_change",
    "grayscale_accuracy_change"
]


# =========================================================
# LOAD DATA
# =========================================================

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "image_id",
        "breed",
        "condition",
        "correct",
        "true_class_margin"
    ] + COLOR_FEATURES

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    print(f"Loaded rows: {len(df)}")
    print(f"Unique images: {df['image_id'].nunique()}")
    print(f"Breeds: {df['breed'].nunique()}")

    return df


# =========================================================
# CREATE ONE ROW PER IMAGE
# =========================================================

def create_image_level_data(df):

    # Confirm one prediction per image and condition.
    duplicates = df.duplicated(
        subset=["image_id", "condition"]
    )

    if duplicates.any():
        raise ValueError(
            "Duplicate image-condition records detected."
        )

    margin_table = df.pivot(
        index="image_id",
        columns="condition",
        values="true_class_margin"
    )

    correctness_table = df.pivot(
        index="image_id",
        columns="condition",
        values="correct"
    )

    probability_table = df.pivot(
        index="image_id",
        columns="condition",
        values="true_probability"
    )

    for condition in CONDITIONS:

        if condition not in margin_table.columns:
            raise ValueError(
                f"Missing condition: {condition}"
            )

    # One copy of the image-level metadata and colour features.
    metadata = (
        df[df["condition"] == "rgb"]
        .set_index("image_id")
        [["breed"] + COLOR_FEATURES]
        .copy()
    )

    result = metadata.copy()

    # Margin changes relative to RGB.
    for condition in CONDITIONS:

        result[f"{condition}_margin"] = (
            margin_table[condition]
        )

        result[f"{condition}_correct"] = (
            correctness_table[condition]
        )

        result[f"{condition}_probability"] = (
            probability_table[condition]
        )

        result[f"{condition}_margin_change"] = (
            margin_table[condition]
            - margin_table["rgb"]
        )

        result[f"{condition}_accuracy_change"] = (
            correctness_table[condition]
            - correctness_table["rgb"]
        )

    result = result.reset_index()

    return result


# =========================================================
# WITHIN-BREED RESIDUALIZATION
# =========================================================

def remove_breed_means(data, column):

    return (
        data[column]
        - data.groupby("breed")[column].transform("mean")
    )


def within_breed_spearman(data, feature, outcome):

    x = remove_breed_means(data, feature)

    y = remove_breed_means(data, outcome)

    valid = (
        x.notna()
        & y.notna()
    )

    if valid.sum() < 5:
        return np.nan

    return float(
        spearmanr(
            x[valid],
            y[valid]
        ).statistic
    )


# =========================================================
# PERMUTATION TEST
# =========================================================

def within_breed_permutation_test(
    data,
    feature,
    outcome,
    permutations=N_PERMUTATIONS
):

    rng = np.random.default_rng(RANDOM_STATE)

    observed = within_breed_spearman(
        data,
        feature,
        outcome
    )

    if not np.isfinite(observed):
        return np.nan, np.nan

    permuted_values = []

    grouped = [
        group.copy()
        for _, group in data.groupby("breed")
    ]

    for _ in range(permutations):

        permuted = data.copy()

        for group in grouped:

            indices = group.index

            shuffled_values = rng.permutation(
                data.loc[indices, feature].values
            )

            permuted.loc[
                indices,
                feature
            ] = shuffled_values

        value = within_breed_spearman(
            permuted,
            feature,
            outcome
        )

        if np.isfinite(value):
            permuted_values.append(value)

    permuted_values = np.asarray(
        permuted_values
    )

    p_value = (
        1 + np.sum(
            np.abs(permuted_values)
            >= abs(observed)
        )
    ) / (
        1 + len(permuted_values)
    )

    return observed, float(p_value)


# =========================================================
# STRATIFIED BOOTSTRAP
# =========================================================

def stratified_bootstrap_ci(
    data,
    feature,
    outcome,
    bootstraps=N_BOOTSTRAPS
):

    rng = np.random.default_rng(
        RANDOM_STATE + 1
    )

    grouped = [
        group.copy()
        for _, group in data.groupby("breed")
    ]

    values = []

    for _ in range(bootstraps):

        sampled_groups = []

        for group in grouped:

            indices = rng.integers(
                0,
                len(group),
                size=len(group)
            )

            sampled_groups.append(
                group.iloc[indices].copy()
            )

        sample = pd.concat(
            sampled_groups,
            ignore_index=True
        )

        value = within_breed_spearman(
            sample,
            feature,
            outcome
        )

        if np.isfinite(value):
            values.append(value)

    if len(values) < 100:
        return np.nan, np.nan

    lower, upper = np.percentile(
        values,
        [2.5, 97.5]
    )

    return float(lower), float(upper)


# =========================================================
# BENJAMINI-HOCHBERG CORRECTION
# =========================================================

def benjamini_hochberg(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float
    )

    adjusted = np.full(
        len(p_values),
        np.nan
    )

    valid_indices = np.where(
        np.isfinite(p_values)
    )[0]

    if len(valid_indices) == 0:
        return adjusted

    valid_p = p_values[valid_indices]

    order = np.argsort(valid_p)

    ranked_p = valid_p[order]

    m = len(ranked_p)

    adjusted_ranked = (
        ranked_p * m
        / np.arange(1, m + 1)
    )

    adjusted_ranked = np.minimum.accumulate(
        adjusted_ranked[::-1]
    )[::-1]

    adjusted_ranked = np.clip(
        adjusted_ranked,
        0,
        1
    )

    original_order = np.empty(m)

    original_order[order] = adjusted_ranked

    adjusted[valid_indices] = original_order

    return adjusted


# =========================================================
# CORRELATION ANALYSIS
# =========================================================

def analyze_correlations(data):

    rows = []

    total_tests = len(COLOR_FEATURES) * len(OUTCOMES)

    completed = 0

    for outcome in OUTCOMES:

        for feature in COLOR_FEATURES:

            completed += 1

            print(
                f"Correlation analysis "
                f"{completed}/{total_tests}: "
                f"{feature} vs {outcome}"
            )

            raw_corr = spearmanr(
                data[feature],
                data[outcome]
            )

            within_corr, permutation_p = (
                within_breed_permutation_test(
                    data,
                    feature,
                    outcome
                )
            )

            ci_lower, ci_upper = (
                stratified_bootstrap_ci(
                    data,
                    feature,
                    outcome
                )
            )

            rows.append({

                "color_feature": feature,

                "outcome": outcome,

                "raw_spearman": float(
                    raw_corr.statistic
                ),

                "raw_p_value": float(
                    raw_corr.pvalue
                ),

                "within_breed_spearman": (
                    within_corr
                ),

                "within_breed_permutation_p": (
                    permutation_p
                ),

                "within_breed_bootstrap_ci_lower": (
                    ci_lower
                ),

                "within_breed_bootstrap_ci_upper": (
                    ci_upper
                )
            })

    result = pd.DataFrame(rows)

    result[
        "within_breed_permutation_p_adjusted"
    ] = benjamini_hochberg(
        result["within_breed_permutation_p"]
    )

    result[
        "raw_p_value_adjusted"
    ] = benjamini_hochberg(
        result["raw_p_value"]
    )

    return result


# =========================================================
# COLOUR GROUP ANALYSIS
# =========================================================

def add_color_groups(data):

    data = data.copy()

    # These are relative groups within this validation sample.
    # They are not universal biological coat-colour categories.

    data["b_star_group"] = pd.qcut(
        data["lab_b_median"],
        q=3,
        labels=[
            "Lower b*",
            "Middle b*",
            "Higher b*"
        ],
        duplicates="drop"
    )

    data["chroma_group"] = pd.qcut(
        data["lab_chroma_median"],
        q=3,
        labels=[
            "Lower chroma",
            "Middle chroma",
            "Higher chroma"
        ],
        duplicates="drop"
    )

    return data


def summarize_color_groups(data):

    rows = []

    grouping_features = [
        "b_star_group",
        "chroma_group"
    ]

    for grouping_feature in grouping_features:

        for group_name, group in data.groupby(
            grouping_feature,
            observed=True
        ):

            rows.append({

                "grouping_feature": grouping_feature,

                "group": str(group_name),

                "images": len(group),

                "breeds": group["breed"].nunique(),

                "mean_lab_a": group[
                    "lab_a_median"
                ].mean(),

                "mean_lab_b": group[
                    "lab_b_median"
                ].mean(),

                "mean_chroma": group[
                    "lab_chroma_median"
                ].mean(),

                "mean_saturation": group[
                    "saturation_mean"
                ].mean(),

                "rgb_accuracy": group[
                    "rgb_correct"
                ].mean(),

                "grayscale_accuracy": group[
                    "grayscale_correct"
                ].mean(),

                "accuracy_change": group[
                    "grayscale_accuracy_change"
                ].mean(),

                "mean_margin_change": group[
                    "grayscale_margin_change"
                ].mean()
            })

    return pd.DataFrame(rows)


# =========================================================
# PAIRED MCNEMAR EXACT TESTS
# =========================================================

def paired_correctness_tests(data):

    rows = []

    for condition in [
        "saturation_75",
        "saturation_50",
        "grayscale"
    ]:

        rgb_correct = data[
            "rgb_correct"
        ].astype(int)

        transformed_correct = data[
            f"{condition}_correct"
        ].astype(int)

        # RGB correct, transformed incorrect.
        b = int(
            (
                (rgb_correct == 1)
                & (transformed_correct == 0)
            ).sum()
        )

        # RGB incorrect, transformed correct.
        c = int(
            (
                (rgb_correct == 0)
                & (transformed_correct == 1)
            ).sum()
        )

        discordant = b + c

        if discordant > 0:

            test = binomtest(
                b,
                discordant,
                p=0.5,
                alternative="two-sided"
            )

            p_value = float(test.pvalue)

        else:
            p_value = 1.0

        rows.append({

            "comparison": f"RGB_vs_{condition}",

            "rgb_correct_transformed_wrong": b,

            "rgb_wrong_transformed_correct": c,

            "discordant_pairs": discordant,

            "exact_mcnemar_p": p_value,

            "rgb_accuracy": float(
                rgb_correct.mean()
            ),

            "transformed_accuracy": float(
                transformed_correct.mean()
            ),

            "accuracy_difference_pp": float(
                (
                    transformed_correct.mean()
                    - rgb_correct.mean()
                ) * 100
            )
        })

    result = pd.DataFrame(rows)

    result["adjusted_p_value"] = (
        benjamini_hochberg(
            result["exact_mcnemar_p"]
        )
    )

    return result


# =========================================================
# BREED-LEVEL COLOUR SENSITIVITY
# =========================================================

def breed_sensitivity_summary(data):

    result = (
        data.groupby("breed")
        .agg(
            images=("image_id", "count"),

            mean_b_star=("lab_b_median", "mean"),

            mean_a_star=("lab_a_median", "mean"),

            mean_chroma=("lab_chroma_median", "mean"),

            mean_saturation=("saturation_mean", "mean"),

            rgb_accuracy=("rgb_correct", "mean"),

            grayscale_accuracy=(
                "grayscale_correct",
                "mean"
            ),

            grayscale_margin_change=(
                "grayscale_margin_change",
                "mean"
            )
        )
        .reset_index()
    )

    result["accuracy_change_pp"] = (
        result["grayscale_accuracy"]
        - result["rgb_accuracy"]
    ) * 100

    return result


# =========================================================
# VISUALIZATIONS
# =========================================================

def create_plots(data, group_summary):

    # Plot 1: b* against grayscale margin change.
    plt.figure(figsize=(9, 6))

    plt.scatter(
        data["lab_b_median"],
        data["grayscale_margin_change"],
        alpha=0.7
    )

    plt.axhline(
        0,
        linestyle="--"
    )

    plt.xlabel(
        "Foreground median CIELAB b*"
    )

    plt.ylabel(
        "Grayscale margin change vs RGB"
    )

    plt.title(
        "Yellow–Blue Coat Colour Axis vs Model Sensitivity"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "b_star_vs_margin_change.png",
        dpi=300
    )

    plt.close()

    # Plot 2: chroma against grayscale margin change.
    plt.figure(figsize=(9, 6))

    plt.scatter(
        data["lab_chroma_median"],
        data["grayscale_margin_change"],
        alpha=0.7
    )

    plt.axhline(
        0,
        linestyle="--"
    )

    plt.xlabel(
        "Foreground median CIELAB chroma"
    )

    plt.ylabel(
        "Grayscale margin change vs RGB"
    )

    plt.title(
        "Coat Colourfulness vs Model Sensitivity"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "chroma_vs_margin_change.png",
        dpi=300
    )

    plt.close()

    # Plot 3: b* tercile comparison.
    b_groups = group_summary[
        group_summary["grouping_feature"] == "b_star_group"
    ]

    plt.figure(figsize=(8, 5))

    plt.bar(
        b_groups["group"].astype(str),
        b_groups["mean_margin_change"]
    )

    plt.axhline(
        0,
        linestyle="--"
    )

    plt.xlabel("Relative b* group")
    plt.ylabel("Mean grayscale margin change")

    plt.title(
        "Classification Sensitivity Across b* Groups"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "b_star_group_comparison.png",
        dpi=300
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

    df = load_data()

    data = create_image_level_data(df)

    data = add_color_groups(data)

    print("\nImage-level analysis data:")
    print(f"Images: {len(data)}")
    print(f"Breeds: {data['breed'].nunique()}")

    print("\nRunning correlation and permutation analysis...")

    correlations = analyze_correlations(data)

    print("\nAnalysing colour groups...")

    group_summary = summarize_color_groups(data)

    print("\nRunning paired correctness tests...")

    paired_tests = paired_correctness_tests(data)

    breed_summary = breed_sensitivity_summary(data)

    # Save all outputs.
    data.to_csv(
        OUTPUT_DIR / "image_level_analysis.csv",
        index=False
    )

    correlations.to_csv(
        OUTPUT_DIR / "color_feature_correlations.csv",
        index=False
    )

    group_summary.to_csv(
        OUTPUT_DIR / "color_group_summary.csv",
        index=False
    )

    paired_tests.to_csv(
        OUTPUT_DIR / "paired_correctness_tests.csv",
        index=False
    )

    breed_summary.to_csv(
        OUTPUT_DIR / "breed_color_sensitivity.csv",
        index=False
    )

    create_plots(
        data,
        group_summary
    )

    # Terminal output.
    print("\nWITHIN-BREED COLOUR CORRELATIONS")
    print("=" * 65)

    print(
        correlations[
            [
                "color_feature",
                "outcome",
                "within_breed_spearman",
                "within_breed_permutation_p",
                "within_breed_permutation_p_adjusted",
                "within_breed_bootstrap_ci_lower",
                "within_breed_bootstrap_ci_upper"
            ]
        ].to_string(index=False)
    )

    print("\nCOLOUR GROUP SUMMARY")
    print("=" * 65)

    print(
        group_summary.to_string(index=False)
    )

    print("\nPAIRED CORRECTNESS TESTS")
    print("=" * 65)

    print(
        paired_tests.to_string(index=False)
    )

    print("\nBREED SENSITIVITY")
    print("=" * 65)

    print(
        breed_summary.to_string(index=False)
    )

    print("\nAll results saved to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
