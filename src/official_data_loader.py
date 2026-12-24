import os
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader
from torchvision import transforms

from src.dataset import PetDataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "oxford-iiit-pet"


def read_trainval_annotations():
    annotation_file = DATA_DIR / "annotations" / "trainval.txt"
    image_dir = DATA_DIR / "images"

    image_paths = []
    breed_names = []

    with open(annotation_file, "r") as file:
        for line in file:
            parts = line.strip().split()

            if not parts:
                continue

            image_id = parts[0]
            image_path = image_dir / f"{image_id}.jpg"

            if not image_path.exists():
                raise FileNotFoundError(
                    f"Annotated image not found: {image_path}"
                )

            breed_name = image_id.rsplit("_", 1)[0]

            image_paths.append(str(image_path))
            breed_names.append(breed_name)

    return image_paths, breed_names


def create_official_dataloaders(batch_size=32):
    image_paths, breed_names = read_trainval_annotations()

    encoder = LabelEncoder()
    labels = encoder.fit_transform(breed_names)

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.15
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    train_dataset = PetDataset(
        train_paths, train_labels, train_transform
    )

    val_dataset = PetDataset(
        val_paths, val_labels, val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    print(f"Official trainval images: {len(image_paths)}")
    print(f"Training images: {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")
    print(f"Breed classes: {len(encoder.classes_)}")

    return train_loader, val_loader, encoder
