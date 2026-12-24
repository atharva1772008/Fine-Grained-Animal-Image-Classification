"""Archived dataset-preparation diagnostic utility."""

import sys
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import get_image_paths


DATA_DIR = str(PROJECT_ROOT / "data" / "oxford-iiit-pet")

# Read images and breed names
image_paths, breed_names = get_image_paths(DATA_DIR)

# Convert breed names into integer labels
encoder = LabelEncoder()
labels = encoder.fit_transform(breed_names)

# Split dataset
train_paths, val_paths, train_labels, val_labels = train_test_split(
    image_paths,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print("Total images:", len(image_paths))
print("Training images:", len(train_paths))
print("Validation images:", len(val_paths))
print("Number of classes:", len(encoder.classes_))

print("\nFirst 10 breed mappings:")

for index, breed in enumerate(encoder.classes_[:10]):
    print(index, ":", breed)

print("\nTraining distribution:")
print(Counter(train_labels))
