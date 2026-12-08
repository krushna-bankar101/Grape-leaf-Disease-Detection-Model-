
from pathlib import Path

import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "datasets" / "processed"
METADATA_PATH = DATASET_ROOT / "metadata.csv"

CLASS_NAMES = [
    "Bacterial_Leaf_Spot",
    "Black_Rot",
    "Downy_Mildew",
    "Esca",
    "Healthy",
    "Leaf_Blight",
    "Powdery_Mildew",
]

CLASS_TO_IDX = {
    class_name: index
    for index, class_name in enumerate(CLASS_NAMES)
}

IMAGE_SIZE = 224


# --------------------------------------------------
# IMAGE TRANSFORMATIONS
# --------------------------------------------------

# Augmentation is applied ONLY to training images.
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(degrees=20),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.15,
        hue=0.03
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Validation and test images receive NO random augmentation.
eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# CUSTOM DATASET
# --------------------------------------------------

class GrapeLeafDataset(Dataset):

    def __init__(self, split, transform=None):

        if split not in ("train", "validation", "test"):
            raise ValueError(f"Invalid split: {split}")

        self.split = split
        self.transform = transform

        self.metadata = pd.read_csv(METADATA_PATH)

        self.metadata = self.metadata[
            self.metadata["split"] == split
        ].copy()

        # Validate class labels.
        unknown_classes = (
            set(self.metadata["class"].unique())
            - set(CLASS_NAMES)
        )

        if unknown_classes:
            raise ValueError(
                f"Unknown classes: {unknown_classes}"
            )

        self.samples = []

        for _, row in self.metadata.iterrows():

            image_path = (
                DATASET_ROOT
                / split
                / row["class"]
                / row["filename"]
            )

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            label = CLASS_TO_IDX[row["class"]]

            self.samples.append(
                (image_path, label)
            )

        if not self.samples:
            raise ValueError(
                f"No images found for split: {split}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# --------------------------------------------------
# DATASET AND DATALOADER CREATION
# --------------------------------------------------

def create_dataloaders(batch_size=4):

    train_dataset = GrapeLeafDataset(
        split="train",
        transform=train_transform
    )

    val_dataset = GrapeLeafDataset(
        split="validation",
        transform=eval_transform
    )

    test_dataset = GrapeLeafDataset(
        split="test",
        transform=eval_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    return (
        train_loader,
        val_loader,
        test_loader
    )


if __name__ == "__main__":

    train_loader, val_loader, test_loader = (
        create_dataloaders(batch_size=4)
    )

    print("Dataset loading successful!")

    print("Train images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))
    print("Test images:", len(test_loader.dataset))

    images, labels = next(iter(train_loader))

    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Labels:", labels.tolist())
