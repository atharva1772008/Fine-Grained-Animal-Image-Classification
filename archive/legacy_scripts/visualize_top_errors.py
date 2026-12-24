"""Archived error-gallery script (functionality included in models/resnet18/evaluate.py)."""

import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import math

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULTS = PROJECT_ROOT / "results" / "resnet18" / "official_evaluation"
IMAGE_DIR = PROJECT_ROOT / "data" / "oxford-iiit-pet" / "images"

df = pd.read_csv(RESULTS / "misclassified_images.csv")

pairs = (
    df.groupby(["true_breed", "predicted_breed"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

top_pairs = pairs.head(5)

selected = []

for _, pair in top_pairs.iterrows():
    matching = df[
        (df["true_breed"] == pair["true_breed"]) &
        (df["predicted_breed"] == pair["predicted_breed"])
    ]

    for _, row in matching.iterrows():
        selected.append(row)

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
plt.savefig(RESULTS / "complete_error_gallery.png", dpi=250)
plt.close(fig)

print(f"Visualized {len(selected)} misclassified images.")
