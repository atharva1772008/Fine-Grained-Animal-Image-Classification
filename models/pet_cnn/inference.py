import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

# Make project root importable regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.pet_cnn.model import PetCNN


DEFAULT_CHECKPOINT = PROJECT_ROOT / "results" / "pet_cnn" / "petcnn_best.pth"


class PetPredictor:

    def __init__(self, checkpoint_path=None):

        if checkpoint_path is None:
            checkpoint_path = DEFAULT_CHECKPOINT

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False
        )

        self.classes = checkpoint["classes"]

        self.model = PetCNN(num_classes=len(self.classes))

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.to(self.device)
        self.model.eval()

        # Must match validation preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

    def predict(self, image):

        image = image.convert("RGB")
        image_tensor = self.transform(image)
        image_tensor = image_tensor.unsqueeze(0).to(self.device)

        with torch.no_grad():

            logits = self.model(image_tensor)

            probabilities = torch.softmax(logits, dim=1)

            top_probs, top_indices = torch.topk(
                probabilities,
                k=3,
                dim=1
            )

        results = []

        for probability, index in zip(
            top_probs[0],
            top_indices[0]
        ):

            breed = self.classes[index.item()]

            results.append({
                "breed": breed.replace("_", " ").title(),
                "confidence": probability.item() * 100
            })

        return results


def main():
    parser = argparse.ArgumentParser(
        description="Run PetCNN inference on a single image."
    )
    parser.add_argument(
        "image_path",
        help="Path to the image to classify"
    )
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
        help="Path to the PetCNN checkpoint"
    )
    args = parser.parse_args()

    predictor = PetPredictor(checkpoint_path=args.checkpoint)
    image = Image.open(args.image_path)

    results = predictor.predict(image)

    print("Predictions:")
    for result in results:
        print(f"{result['breed']}: {result['confidence']:.2f}%")


if __name__ == "__main__":
    main()
