
import torch
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from torchvision import models
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from dataset_loader import WaferDataset, image_transform


# --------------------------------
# PATH CONFIGURATION
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TEST_CSV = PROJECT_ROOT / "data" / "processed" / "test.csv"
IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "images"

MODEL_PATH = PROJECT_ROOT / "models" / "resnet50_best.pth"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------
# LOAD TEST DATASET
# --------------------------------

print("Loading original test dataset...")

test_dataset = WaferDataset(
    csv_file=TEST_CSV,
    image_dir=IMAGE_DIR,
    transform=image_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

print("Test images:", len(test_dataset))


# --------------------------------
# LOAD TRAINED MODEL
# --------------------------------

print("\nLoading trained ResNet-50...")

model = models.resnet50(weights=None)

input_features = model.fc.in_features

model.fc = torch.nn.Sequential(
    torch.nn.Linear(input_features, 256),
    torch.nn.ReLU(),
    torch.nn.Dropout(0.4),
    torch.nn.Linear(256, 2)
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(device)
model.eval()

print("Trained model loaded successfully!")


# --------------------------------
# MAKE PREDICTIONS
# --------------------------------

actual_labels = []
predicted_labels = []

print("\nEvaluating test images...")

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        actual_labels.extend(labels.numpy())
        predicted_labels.extend(predictions.cpu().numpy())


# --------------------------------
# CALCULATE METRICS
# --------------------------------

accuracy = accuracy_score(
    actual_labels,
    predicted_labels
)

print("\nTest Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        actual_labels,
        predicted_labels,
        labels=[0, 1],
        target_names=["Healthy", "Defective"],
        zero_division=0
    )
)


# --------------------------------
# CONFUSION MATRIX
# --------------------------------

cm = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=[0, 1]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Healthy", "Defective"]
)

display.plot(cmap="Blues", values_format="d")

plt.title("ResNet-50 Test Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.show()

print("\nConfusion matrix saved successfully!")

print("\nEvaluation completed!")
