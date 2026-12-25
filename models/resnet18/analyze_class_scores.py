
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from models.resnet18.model import PetResNet18


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "results"
    / "resnet18"
    / "resnet18_official_finetuned_best.pth"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "resnet18"
    / "grad_cam_validation"
)

INPUT_CSV = RESULTS_DIR / "grad_cam_validation_results.csv"

OUTPUT_CSV = RESULTS_DIR / "bengal_egyptian_mau_class_scores.csv"

IMAGE_DIR = PROJECT_ROOT / "data" / "oxford-iiit-pet" / "images"

TARGET_IMAGES = [
    "Bengal_125.jpg",
    "Bengal_188.jpg"
]

TRUE_CLASS = "Bengal"
PREDICTED_CLASS = "Egyptian_Mau"


def load_model(device):

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    classes = checkpoint["classes"]

    model = PetResNet18(
        num_classes=len(classes),
        pretrained=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, classes


def get_transform():

    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def analyze():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    model, classes = load_model(device)
    transform = get_transform()

    if TRUE_CLASS not in classes:
        raise ValueError(f"{TRUE_CLASS} not found in checkpoint classes")

    if PREDICTED_CLASS not in classes:
        raise ValueError(
            f"{PREDICTED_CLASS} not found in checkpoint classes"
        )

    true_index = classes.index(TRUE_CLASS)
    predicted_index = classes.index(PREDICTED_CLASS)

    validation_df = pd.read_csv(INPUT_CSV)

    rows = []

    print("\n" + "=" * 65)
    print("BENGAL VS EGYPTIAN MAU CLASS SCORE ANALYSIS")
    print("=" * 65)

    for image_name in TARGET_IMAGES:

        image_path = IMAGE_DIR / image_name

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        image = Image.open(image_path).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)

        with torch.inference_mode():
            logits = model(tensor)
            probabilities = F.softmax(logits, dim=1)[0]

        bengal_logit = logits[0, true_index].item()
        mau_logit = logits[0, predicted_index].item()

        bengal_probability = probabilities[true_index].item() * 100
        mau_probability = probabilities[predicted_index].item() * 100

        logit_difference = bengal_logit - mau_logit

        top_probabilities, top_indices = torch.topk(
            probabilities,
            k=5
        )

        csv_row = validation_df[
            validation_df["image"] == image_name
        ]

        print(f"\nImage: {image_name}")
        print("-" * 45)

        print(
            f"Bengal probability       : "
            f"{bengal_probability:.4f}%"
        )

        print(
            f"Egyptian Mau probability : "
            f"{mau_probability:.4f}%"
        )

        print(
            f"Bengal logit             : "
            f"{bengal_logit:.4f}"
        )

        print(
            f"Egyptian Mau logit       : "
            f"{mau_logit:.4f}"
        )

        print(
            f"Logit difference         : "
            f"{logit_difference:.4f}"
        )

        print("\nTop 5 predictions:")

        top5 = {}

        for rank, (probability, index) in enumerate(
            zip(top_probabilities, top_indices),
            start=1
        ):
            breed = classes[index.item()]
            confidence = probability.item() * 100

            top5[f"top{rank}_breed"] = breed
            top5[f"top{rank}_probability"] = confidence

            print(
                f"{rank}. {breed}: {confidence:.4f}%"
            )

        rows.append({
            "image": image_name,
            "bengal_probability": bengal_probability,
            "egyptian_mau_probability": mau_probability,
            "bengal_logit": bengal_logit,
            "egyptian_mau_logit": mau_logit,
            "bengal_minus_mau_logit": logit_difference,
            **top5
        })

    output = pd.DataFrame(rows)
    output.to_csv(OUTPUT_CSV, index=False)

    print("\n" + "=" * 65)
    print(f"Results saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    analyze()
