"""Archived PetCNN single-image prediction check."""

import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.pet_cnn.inference import PetPredictor

predictor = PetPredictor()

image_path = PROJECT_ROOT / "data" / "oxford-iiit-pet" / "images" / "Abyssinian_1.jpg"

image = Image.open(image_path)

results = predictor.predict(image)

print("\nPredictions:")

for result in results:
    print(
        f"{result['breed']}: "
        f"{result['confidence']:.2f}%"
    )
