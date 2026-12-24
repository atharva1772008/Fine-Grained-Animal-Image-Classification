"""Archived PetCNN forward-pass sanity check."""

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.pet_cnn.model import PetCNN

model = PetCNN(num_classes=37)

# Simulate one RGB image
dummy_input = torch.randn(1, 3, 224, 224)

# Forward pass
with torch.no_grad():
    output = model(dummy_input)

print("Input shape:", dummy_input.shape)
print("Output shape:", output.shape)

total_params = sum(
    p.numel() for p in model.parameters()
)

print("Total parameters:", total_params)
