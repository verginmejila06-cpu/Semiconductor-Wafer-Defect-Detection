
import torch
import torch.nn as nn
import pandas as pd

from pathlib import Path
from torchvision import models
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset_loader import WaferDataset, image_transform


# --------------------------------
# CONFIGURATION
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_DIR = PROJECT_ROOT / "data" / "processed" / "augmented"
VALIDATION_CSV = PROJECT_ROOT / "data" / "processed" / "validation.csv"
IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "images"

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 0.0001

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)


# --------------------------------
# LOAD DATASETS
# --------------------------------

print("\nLoading training dataset...")

train_dataset = WaferDataset(
    csv_file=TRAIN_DIR / "augmented_train.csv",
    image_dir=TRAIN_DIR,
    transform=image_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

print("Training images:", len(train_dataset))


print("\nLoading validation dataset...")

validation_dataset = WaferDataset(
    csv_file=VALIDATION_CSV,
    image_dir=IMAGE_DIR,
    transform=image_transform
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

print("Validation images:", len(validation_dataset))


# --------------------------------
# CALCULATE CLASS WEIGHTS
# --------------------------------

class_counts = (
    train_dataset.data["class_name"]
    .value_counts()
    .reindex(["Healthy", "Defective"])
)

class_weights = len(train_dataset) / (
    2 * torch.tensor(class_counts.values, dtype=torch.float32)
)

class_weights = class_weights.to(device)

print("\nClass weights:", class_weights)


# --------------------------------
# LOAD PRETRAINED RESNET-50
# --------------------------------

print("\nLoading ResNet-50...")

model = models.resnet50(
    weights=models.ResNet50_Weights.DEFAULT
)

# Freeze pretrained layers
for parameter in model.parameters():
    parameter.requires_grad = False

# Replace classifier
input_features = model.fc.in_features

model.fc = nn.Sequential(
    nn.Linear(input_features, 256),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(256, 2)
)

model = model.to(device)

print("ResNet-50 ready!")


# --------------------------------
# LOSS AND OPTIMIZER
# --------------------------------

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.Adam(
    model.fc.parameters(),
    lr=LEARNING_RATE
)


# --------------------------------
# TRAINING AND VALIDATION
# --------------------------------

best_accuracy = 0.0

for epoch in range(EPOCHS):

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    # Training
    model.train()

    # Keep frozen backbone in evaluation mode
    # so its BatchNorm statistics do not change.
    model.eval()
    model.fc.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(
        train_loader,
        desc="Training"
    ):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        total += labels.size(0)
        correct += (predictions == labels).sum().item()

    train_accuracy = 100 * correct / total
    average_loss = running_loss / len(train_loader)

    # Validation
    model.eval()

    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in tqdm(
            validation_loader,
            desc="Validation"
        ):

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            val_total += labels.size(0)

            val_correct += (
                predictions == labels
            ).sum().item()

    val_accuracy = 100 * val_correct / val_total

    print(f"\nTraining Loss: {average_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    # Save best model
    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_accuracy": val_accuracy,
                "class_mapping": {
                    "Healthy": 0,
                    "Defective": 1
                }
            },
            MODEL_DIR / "resnet50_best.pth"
        )

        print("Best model saved!")

print("\nTraining completed!")

print(f"Best validation accuracy: {best_accuracy:.2f}%")

print("Model saved in:", MODEL_DIR)
