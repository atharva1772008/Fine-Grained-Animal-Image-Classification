import os
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


class PetDataset(Dataset):

    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        label = self.labels[index]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


def get_transforms():

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ToTensor()
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    return train_transform, val_transform


def get_image_paths(data_dir):

    image_dir = os.path.join(data_dir, "images")

    image_paths = []
    breed_names = []

    for filename in os.listdir(image_dir):

        if filename.lower().endswith(".jpg"):

            breed_name = filename.rsplit("_", 1)[0]

            image_path = os.path.join(image_dir, filename)

            image_paths.append(image_path)
            breed_names.append(breed_name)

    return image_paths, breed_names


def create_dataloaders(
    data_dir="data/oxford-iiit-pet",
    batch_size=32
):
    """Create the PetCNN train/validation loaders.

    This preserves the original PetCNN split (80:20 stratified over the
    images discovered on disk, random_state=42) and its preprocessing.
    """

    # Get image paths and breed labels
    image_paths, breed_names = get_image_paths(data_dir)

    # Encode breed labels
    encoder = LabelEncoder()
    labels = encoder.fit_transform(breed_names)

    # Stratified train-validation split
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    # Get image transformations
    train_transform, val_transform = get_transforms()

    # Create datasets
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

    # Create DataLoaders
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
