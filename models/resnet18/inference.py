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

from models.resnet18.model import PetResNet18


DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "results" / "resnet18" / "resnet18_official_finetuned_best.pth"
)


class ResNetPetPredictor:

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

        self.model = PetResNet18(
            num_classes=len(self.classes),
            pretrained=False
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ])

    def predict(self, image):

        image = image.convert("RGB")

        tensor = self.transform(image)
        tensor = tensor.unsqueeze(0).to(self.device)

        with torch.no_grad():

            logits = self.model(tensor)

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

            results.append({
                "breed": self.classes[index.item()].replace(
                    "_", " "
                ).title(),
                "confidence": probability.item() * 100
            })

        return results


def main():
    parser = argparse.ArgumentParser(
        description="Run ResNet18 inference on a single image."
    )
    parser.add_argument(
        "image_path",
        help="Path to the image to classify"
    )
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
        help="Path to the ResNet18 checkpoint"
    )
    args = parser.parse_args()

    predictor = ResNetPetPredictor(checkpoint_path=args.checkpoint)
    image = Image.open(args.image_path)

    results = predictor.predict(image)

    print("Predictions:")
    for result in results:
        print(f"{result['breed']}: {result['confidence']:.2f}%")


if __name__ == "__main__":
    main()
