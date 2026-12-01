
import cv2
import torch
import torch.nn as nn

from pathlib import Path
from torchvision import models, transforms
from PIL import Image


# --------------------------------
# CONFIGURATION
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "resnet50_best.pth"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# --------------------------------
# LOAD RESNET-50
# --------------------------------

model = models.resnet50(weights=None)

input_features = model.fc.in_features

model.fc = nn.Sequential(
    nn.Linear(input_features, 256),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(256, 2)
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(device)
model.eval()

print("ResNet-50 loaded successfully!")


# --------------------------------
# IMAGE TRANSFORMATION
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
# PREDICT IMAGE REGION
# --------------------------------

def predict_region(region):

    image = Image.fromarray(
        cv2.cvtColor(region, cv2.COLOR_BGR2RGB)
    )

    image_tensor = image_transform(image)
    image_tensor = image_tensor.unsqueeze(0).to(device)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        defective_probability = probabilities[0][1].item()

    return defective_probability


# --------------------------------
# START WEBCAM
# --------------------------------

camera = cv2.VideoCapture(0)

if not camera.isOpened():

    print("Error: Webcam could not be opened.")

    raise SystemExit


print("\nLive defect detection started!")
print("Press Q to stop the camera.")

while True:

    ret, frame = camera.read()

    if not ret:
        print("Unable to read camera frame.")
        break

    height, width = frame.shape[:2]

    patch_size = 224
    stride = 112

    detected_regions = 0

    # Scan overlapping image regions
    for y in range(0, height - patch_size + 1, stride):

        for x in range(0, width - patch_size + 1, stride):

            region = frame[
                y:y + patch_size,
                x:x + patch_size
            ]

            probability = predict_region(region)

            # Experimental threshold
            if probability >= 0.80:

                detected_regions += 1

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + patch_size, y + patch_size),
                    (0, 0, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Defective: {probability * 100:.1f}%",
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    2
                )

    # Display status
    status = (
        "Defective regions detected"
        if detected_regions > 0
        else "No defective regions detected"
    )

    cv2.putText(
        frame,
        status,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255) if detected_regions else (0, 255, 0),
        2
    )

    cv2.imshow(
        "ResNet-50 Wafer Defect Detection Demo",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# --------------------------------
# RELEASE RESOURCES
# --------------------------------

camera.release()
cv2.destroyAllWindows()

print("\nDetection demo stopped.")
