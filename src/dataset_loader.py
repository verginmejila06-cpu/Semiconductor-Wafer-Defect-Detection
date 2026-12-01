
import pandas as pd
import torch

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# --------------------------------
# PATH CONFIGURATION
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "augmented"

CSV_PATH = DATA_DIR / "augmented_train.csv"

# --------------------------------
# IMAGE TRANSFORMATIONS
# --------------------------------

image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# --------------------------------
# CLASS MAPPING
# --------------------------------

class_to_index = {
    "Healthy": 0,
    "Defective": 1
}


# --------------------------------
# CUSTOM DATASET
# --------------------------------

class WaferDataset(Dataset):

    def __init__(self, csv_file, image_dir, transform=None):

        self.data = pd.read_csv(csv_file)

        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = self.image_dir / row["file_name"]

        image = Image.open(image_path).convert("RGB")

        label = class_to_index[row["class_name"]]

        if self.transform:
            image = self.transform(image)

        return image, label


# --------------------------------
# CREATE DATASET AND DATALOADER
# --------------------------------

def get_train_loader(batch_size=8):

    dataset = WaferDataset(
        csv_file=CSV_PATH,
        image_dir=DATA_DIR,
        transform=image_transform
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    return loader


# --------------------------------
# TEST DATA LOADING
# --------------------------------

if __name__ == "__main__":

    print("Loading augmented wafer dataset...")

    train_loader = get_train_loader()

    print("Total images:", len(train_loader.dataset))
    print("Number of batches:", len(train_loader))

    images, labels = next(iter(train_loader))

    print("\nBatch image shape:", images.shape)
    print("Batch label shape:", labels.shape)

    print("\nDataset loader working successfully!")
