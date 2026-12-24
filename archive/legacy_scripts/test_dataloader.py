"""Archived dataloader sanity check."""

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import create_dataloaders

train_loader, val_loader, encoder = create_dataloaders(
    data_dir=str(PROJECT_ROOT / "data" / "oxford-iiit-pet")
)

# Get one training batch
images, labels = next(iter(train_loader))

print("Image batch shape:", images.shape)
print("Label batch shape:", labels.shape)

print("Image dtype:", images.dtype)
print("Label dtype:", labels.dtype)

print("First 10 labels:", labels[:10])

print("Number of training batches:", len(train_loader))
print("Number of validation batches:", len(val_loader))
print("Number of classes:", len(encoder.classes_))
