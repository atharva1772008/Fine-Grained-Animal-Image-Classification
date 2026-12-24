"""Archived error-analysis script (functionality included in models/resnet18/evaluate.py)."""

import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULTS = PROJECT_ROOT / "results" / "resnet18" / "official_evaluation"
IMAGE_DIR = PROJECT_ROOT / "data" / "oxford-iiit-pet" / "images"

# Load misclassified predictions
df = pd.read_csv(RESULTS / "misclassified_images.csv")

# Count true breed -> predicted breed combinations
pairs = (
    df.groupby(["true_breed", "predicted_breed"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

# Remove same-breed pairs if present
pairs = pairs[
    pairs["true_breed"] != pairs["predicted_breed"]
]

print("\nMost frequent breed confusions:")
print(pairs.head(15).to_string(index=False))

pairs.to_csv(
    RESULTS / "breed_confusion_pairs.csv",
    index=False
)

# Display examples from the most frequent confusion pairs
top_pairs = pairs.head(6)

fig, axes = plt.subplots(
    2, 3,
    figsize=(14, 9)
)

axes = axes.flatten()

for ax, (_, pair) in zip(axes, top_pairs.iterrows()):
    matching = df[
        (df["true_breed"] == pair["true_breed"]) &
        (df["predicted_breed"] == pair["predicted_breed"])
    ]

    filename = matching.iloc[0]["image"]
    image_path = IMAGE_DIR / filename

    image = Image.open(image_path).convert("RGB")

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

plt.savefig(
    RESULTS / "top_confusion_examples.png",
    dpi=250
)

plt.close(fig)

print("\nSaved:")
print("- breed_confusion_pairs.csv")
print("- top_confusion_examples.png")
