
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from PIL import Image
from sklearn.metrics import accuracy_score
from tqdm import tqdm

# Make project root importable
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.resnet18.model import PetResNet18
from src.official_data_loader import create_official_dataloaders


CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "results"
    / "resnet18"
    / "resnet18_official_finetuned_best.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "resnet18"
    / "grad_cam_validation"
)


class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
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

    def generate(self, input_tensor, class_index=None):

        self.model.zero_grad(set_to_none=True)

        self.activations = None
        self.gradients = None

        input_tensor = input_tensor.detach().requires_grad_(True)

        with torch.enable_grad():

            logits = self.model(input_tensor)

            if class_index is None:
                class_index = logits.argmax(dim=1).item()

            score = logits[:, class_index]

            score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError(
                "Grad-CAM failed to capture activations or gradients."
            )

        weights = self.gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (weights * self.activations).sum(dim=1)

        cam = torch.relu(cam)

        cam = cam.squeeze(0)

        cam -= cam.min()

        cam /= cam.max() + 1e-8

        return (
            cam.detach().cpu().numpy(),
            logits.detach()
        )

    def remove_hooks(self):

        self.forward_handle.remove()


def save_cam_visualization(image, cam, output_dir, prefix):

    output_dir.mkdir(parents=True, exist_ok=True)

    # Resize original image to model input dimensions.
    original = image.convert("RGB").resize((224, 224))

    # Upsample CAM to image dimensions.
    heatmap = Image.fromarray(
        np.uint8(cam * 255)
    ).resize(
        (224, 224),
        Image.Resampling.BILINEAR
    )

    heatmap_array = np.array(heatmap) / 255.0

    # Apply Jet colormap.
    colored_heatmap = plt.get_cmap("jet")(
        heatmap_array
    )[:, :, :3]

    colored_heatmap = Image.fromarray(
        np.uint8(colored_heatmap * 255)
    )

    # Overlay heatmap on original image.
    overlay = Image.blend(
        original,
        colored_heatmap,
        alpha=0.4
    )

    colored_heatmap.save(
        output_dir / f"{prefix}_heatmap.png"
    )

    overlay.save(
        output_dir / f"{prefix}_overlay.png"
    )


def load_model(device, classes):

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    checkpoint_classes = checkpoint["classes"]

    if list(checkpoint_classes) != list(classes):
        raise ValueError(
            "Class ordering in checkpoint does not match "
            "the official validation encoder."
        )

    model = PetResNet18(
        num_classes=len(classes),
        pretrained=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    return model


def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Generate Grad-CAM visualizations for the official "
            "Oxford-IIIT Pet validation split."
        )
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--correct-per-class",
        type=int,
        default=2,
        help=(
            "Maximum number of correctly classified examples "
            "to visualize per breed."
        )
    )

    parser.add_argument(
        "--output",
        type=str,
        default=str(OUTPUT_DIR)
    )

    return parser.parse_args()


def main():

    args = parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    output_dir = Path(args.output)

    correct_dir = output_dir / "correct"
    incorrect_dir = output_dir / "incorrect"

    correct_dir.mkdir(parents=True, exist_ok=True)
    incorrect_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nDevice: {device}")
    print("\nLoading official validation dataset...")

    _, val_loader, encoder = create_official_dataloaders(
        batch_size=args.batch_size
    )

    classes = encoder.classes_.tolist()

    model = load_model(
        device=device,
        classes=classes
    )

    # Final residual block of ResNet18.
    target_layer = model.model.layer4[-1]

    grad_cam = GradCAM(
        model=model,
        target_layer=target_layer
    )

    val_dataset = val_loader.dataset

    y_true = []
    y_pred = []

    records = []

    correct_counts = {
        class_name: 0 for class_name in classes
    }

    correct_visualizations = 0
    incorrect_visualizations = 0

    print("\nGenerating validation Grad-CAM visualizations...")

    sample_index = 0

    try:

        for images, labels in tqdm(
            val_loader,
            desc="Processing validation images"
        ):

            for i in range(len(labels)):

                image_tensor = images[i].unsqueeze(0).to(device)

                true_label = labels[i].item()

                image_path = Path(
                    val_dataset.image_paths[sample_index]
                )

                image_name = image_path.name

                true_breed = classes[true_label]

                # Load original image.
                image = Image.open(
                    image_path
                ).convert("RGB")

                # Generate Grad-CAM for predicted class.
                predicted_cam, logits = grad_cam.generate(
                    image_tensor
                )

                probabilities = torch.softmax(
                    logits,
                    dim=1
                )

                confidence, predicted_index = probabilities.max(
                    dim=1
                )

                predicted_index = predicted_index.item()

                confidence = confidence.item() * 100

                predicted_breed = classes[predicted_index]

                is_correct = (
                    true_label == predicted_index
                )

                y_true.append(true_label)
                y_pred.append(predicted_index)

                save_visualization = False

                if is_correct:

                    if (
                        correct_counts[true_breed]
                        < args.correct_per_class
                    ):

                        save_visualization = True

                        correct_counts[true_breed] += 1

                        sample_output_dir = (
                            correct_dir / image_path.stem
                        )

                        sample_output_dir.mkdir(
                            parents=True,
                            exist_ok=True
                        )

                        image.resize(
                            (224, 224)
                        ).save(
                            sample_output_dir / "original.png"
                        )

                        save_cam_visualization(
                            image=image,
                            cam=predicted_cam,
                            output_dir=sample_output_dir,
                            prefix="predicted"
                        )

                        correct_visualizations += 1

                else:

                    # Save every misclassified validation image.
                    save_visualization = True

                    sample_output_dir = (
                        incorrect_dir / image_path.stem
                    )

                    sample_output_dir.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    image.resize(
                        (224, 224)
                    ).save(
                        sample_output_dir / "original.png"
                    )

                    # Attention for the predicted breed.
                    save_cam_visualization(
                        image=image,
                        cam=predicted_cam,
                        output_dir=sample_output_dir,
                        prefix="predicted"
                    )

                    # Attention for the actual breed.
                    true_cam, _ = grad_cam.generate(
                        image_tensor,
                        class_index=true_label
                    )

                    save_cam_visualization(
                        image=image,
                        cam=true_cam,
                        output_dir=sample_output_dir,
                        prefix="true_class"
                    )

                    incorrect_visualizations += 1

                records.append({

                    "image": image_name,

                    "true_breed": true_breed,

                    "predicted_breed": predicted_breed,

                    "confidence": round(confidence, 4),

                    "correct": is_correct,

                    "visualization_saved": save_visualization

                })

                sample_index += 1

    finally:

        grad_cam.remove_hooks()

    # Calculate validation accuracy.
    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    results_df = pd.DataFrame(records)

    results_df.to_csv(
        output_dir / "grad_cam_validation_results.csv",
        index=False
    )

    # Save breed-wise visualization counts.
    breed_counts = pd.DataFrame({

        "breed": classes,

        "correct_visualizations": [
            correct_counts[class_name]
            for class_name in classes
        ]

    })

    breed_counts.to_csv(
        output_dir / "correct_visualization_counts.csv",
        index=False
    )

    # Summary.
    print("\n" + "=" * 50)
    print("GRAD-CAM VALIDATION ANALYSIS")
    print("=" * 50)

    print(f"Validation images       : {len(records)}")
    print(f"Validation accuracy     : {accuracy * 100:.2f}%")
    print(f"Correct predictions     : {sum(y == p for y, p in zip(y_true, y_pred))}")
    print(f"Incorrect predictions   : {len(records) - sum(y == p for y, p in zip(y_true, y_pred))}")

    print("\nSaved visualizations")
    print("-------------------------")
    print(f"Correct examples        : {correct_visualizations}")
    print(f"Incorrect examples      : {incorrect_visualizations}")

    print(f"\nResults saved in: {output_dir}")


if __name__ == "__main__":
    main()
