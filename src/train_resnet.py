
import torch
import torch.nn as nn
from torchvision import models

# --------------------------------
# DEVICE CONFIGURATION
# --------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# --------------------------------
# LOAD PRETRAINED RESNET-50
# --------------------------------

print("\nLoading pretrained ResNet-50...")

weights = models.ResNet50_Weights.DEFAULT

model = models.resnet50(weights=weights)

print("Pretrained ResNet-50 loaded!")

# --------------------------------
# FREEZE PRETRAINED LAYERS
# --------------------------------

for parameter in model.parameters():
    parameter.requires_grad = False

print("Pretrained layers frozen!")

# --------------------------------
# CREATE NEW CLASSIFIER
# --------------------------------

input_features = model.fc.in_features

model.fc = nn.Sequential(
    nn.Linear(input_features, 256),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(256, 2)
)

print("New classifier created!")

# --------------------------------
# MOVE MODEL TO GPU
# --------------------------------

model = model.to(device)

print("\nModel is ready for training!")

print("Output classes: Healthy, Defective")
print("Input features:", input_features)

print("\nTrainable parameters:")

trainable = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print(trainable)

print("\nTotal parameters:")

total = sum(
    p.numel()
    for p in model.parameters()
)

print(total)
