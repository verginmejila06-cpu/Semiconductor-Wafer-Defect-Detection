
import pandas as pd
import torch
import random
import numpy as np

from pathlib import Path
from PIL import Image, ImageEnhance
from torchvision import transforms
from tqdm import tqdm


# --------------------------------
# PATH CONFIGURATION
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "images"
TRAIN_CSV = PROJECT_ROOT / "data" / "processed" / "train.csv"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "augmented"

TARGET_IMAGES = 10000
IMAGE_SIZE = 224
RANDOM_STATE = 42

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)


# --------------------------------
# AUGMENTATION PIPELINE
# --------------------------------

augmentation = transforms.Compose([
    transforms.RandomRotation(degrees=30),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.ColorJitter(
        brightness=0.3,
        contrast=0.3
    ),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
])


# --------------------------------
# GAUSSIAN NOISE
# --------------------------------

def add_gaussian_noise(image):

    image_array = np.array(image).astype(np.float32)

    noise = np.random.normal(
        loc=0,
        scale=10,
        size=image_array.shape
    )

    noisy_image = np.clip(
        image_array + noise,
        0,
        255
    ).astype(np.uint8)

    return Image.fromarray(noisy_image)


# --------------------------------
# MAIN AUGMENTATION
# --------------------------------

def main():

    print("Loading training dataset...")

    df = pd.read_csv(TRAIN_CSV)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    total_original = len(df)

    print("Original training images:", total_original)

    if total_original >= TARGET_IMAGES:
        print("Training dataset already meets target.")
        return

    # Save augmented image metadata
    augmented_records = []

    for index, row in tqdm(
        df.iterrows(),
        total=len(df),
        desc="Augmenting images"
    ):

        image_path = IMAGE_DIR / row["file_name"]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

            # Save resized original image
            image = image.resize(
                (IMAGE_SIZE, IMAGE_SIZE)
            )

            original_name = f"original_{index}.jpg"

            image.save(
                OUTPUT_DIR / original_name,
                quality=95
            )

            augmented_records.append({
                "file_name": original_name,
                "class_name": row["class_name"]
            })

    remaining = TARGET_IMAGES - total_original

    print("\nGenerating", remaining, "augmented images...")

    for number in tqdm(range(remaining), desc="Creating images"):

        row = df.iloc[number % len(df)]

        image_path = IMAGE_DIR / row["file_name"]

        with Image.open(image_path) as image:

            image = image.convert("RGB")

            augmented_image = augmentation(image)

            # Randomly add Gaussian noise
            if random.random() < 0.5:
                augmented_image = add_gaussian_noise(
                    augmented_image
                )

            file_name = f"augmented_{number}.jpg"

            augmented_image.save(
                OUTPUT_DIR / file_name,
                quality=95
            )

            augmented_records.append({
                "file_name": file_name,
                "class_name": row["class_name"]
            })

    # Save metadata
    augmented_df = pd.DataFrame(augmented_records)

    augmented_df.to_csv(
        OUTPUT_DIR / "augmented_train.csv",
        index=False
    )

    print("\nData augmentation completed!")

    print("Total training images:", len(augmented_df))

    print("\nClass distribution:")
    print(augmented_df["class_name"].value_counts())

    print("\nSaved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
