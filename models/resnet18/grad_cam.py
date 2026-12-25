
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from PIL import Image

# Make project root importable
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.resnet18.inference import ResNetPetPredictor


class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.forward_handle = target_layer.register_forward_hook(
            self.save_activation
        )

    def save_activation(self, module, inputs, output):

        self.activations = output

        if output.requires_grad:
            output.register_hook(self.save_gradient)

    def save_gradient(self, gradient):

        self.gradients = gradient

    def generate(self, input_tensor):

        self.model.zero_grad(set_to_none=True)

        self.activations = None
        self.gradients = None

        input_tensor = input_tensor.detach().requires_grad_(True)

        with torch.enable_grad():

            logits = self.model(input_tensor)

            predicted_index = logits.argmax(dim=1).item()

            score = logits[:, predicted_index]

            score.backward()

        if self.activations is None:
            raise RuntimeError("Grad-CAM failed to capture activations.")

        if self.gradients is None:
            raise RuntimeError("Grad-CAM failed to capture gradients.")

        weights = self.gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (weights * self.activations).sum(dim=1)

        cam = torch.relu(cam)

        cam = cam.squeeze(0)

        cam -= cam.min()

        cam /= cam.max() + 1e-8

        probabilities = torch.softmax(logits.detach(), dim=1)

        confidence = probabilities[0, predicted_index].item() * 100

        return (
            cam.detach().cpu().numpy(),
            predicted_index,
            confidence
        )

    def remove_hooks(self):

        self.forward_handle.remove()


def create_visualizations(image, cam, output_dir):

    output_dir.mkdir(parents=True, exist_ok=True)

    original = image.convert("RGB").resize((224, 224))

    heatmap = Image.fromarray(
        np.uint8(cam * 255)
    ).resize(
        (224, 224),
        Image.Resampling.BILINEAR
    )

    heatmap_array = np.array(heatmap)

    colored_heatmap = plt.get_cmap("jet")(
        heatmap_array / 255.0
    )[:, :, :3]

    colored_heatmap = Image.fromarray(
        np.uint8(colored_heatmap * 255)
    )

    overlay = Image.blend(
        original,
        colored_heatmap,
        alpha=0.4
    )

    original.save(output_dir / "original.png")
    colored_heatmap.save(output_dir / "heatmap.png")
    overlay.save(output_dir / "overlay.png")

    print(f"\nVisualizations saved to: {output_dir}")


def main():

    parser = argparse.ArgumentParser(
        description="Generate Grad-CAM visualizations for ResNet18."
    )

    parser.add_argument(
        "image_path",
        help="Path to input image"
    )

    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional model checkpoint path"
    )

    parser.add_argument(
        "--output",
        default=str(
            PROJECT_ROOT / "results" / "resnet18" / "grad_cam"
        ),
        help="Output directory"
    )

    args = parser.parse_args()

    image_path = Path(args.image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    predictor = ResNetPetPredictor(
        checkpoint_path=args.checkpoint
    )

    model = predictor.model
    model.eval()

    # Final residual block of ResNet18.
    target_layer = model.model.layer4[-1]

    grad_cam = GradCAM(
        model=model,
        target_layer=target_layer
    )

    try:

        image = Image.open(image_path).convert("RGB")

        input_tensor = predictor.transform(image)
        input_tensor = input_tensor.unsqueeze(0).to(
            predictor.device
        )

        # One forward pass generates both prediction and Grad-CAM.
        cam, predicted_index, confidence = grad_cam.generate(
            input_tensor
        )

        predicted_breed = (
            predictor.classes[predicted_index]
            .replace("_", " ")
            .title()
        )

        print("\nPrediction")
        print("-------------------------")
        print(f"Breed      : {predicted_breed}")
        print(f"Confidence : {confidence:.2f}%")

        output_dir = (
            Path(args.output) / image_path.stem
        )

        create_visualizations(
            image=image,
            cam=cam,
            output_dir=output_dir
        )

    finally:

        grad_cam.remove_hooks()


if __name__ == "__main__":
    main()
