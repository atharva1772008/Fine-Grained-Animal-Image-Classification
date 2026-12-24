"""Archived legacy ResNet18 dataloader using the pre-official split.

Preserved for reference with the archived ResNet18 experiments. The maintained
ResNet18 pipeline uses ``src.official_data_loader``.
"""

from torch.utils.data import DataLoader
from torchvision import transforms

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.dataset import PetDataset, get_image_paths


def create_resnet_dataloaders(
    data_dir="data/oxford-iiit-pet",
    batch_size=32
):

    image_paths, breed_names = get_image_paths(data_dir)

    encoder = LabelEncoder()
    labels = encoder.fit_transform(breed_names)

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    # ImageNet normalization
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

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
        transforms.Normalize(mean, std)
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    train_dataset = PetDataset(
        train_paths,
        train_labels,
        transform=train_transform
    )

    val_dataset = PetDataset(
        val_paths,
        val_labels,
        transform=val_transform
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

    return train_loader, val_loader, encoder
