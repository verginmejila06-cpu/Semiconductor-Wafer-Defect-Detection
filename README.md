
# Semiconductor Wafer Defect Detection Using ResNet-50

## 1. Project Overview

This project develops a deep learning-based semiconductor wafer defect classification system using a pretrained ResNet-50 model.

The system classifies wafer images into two categories:

- Healthy
- Defective

It also includes an experimental OpenCV webcam demonstration using image-region scanning.

## 2. Objectives

- Prepare semiconductor wafer image data.
- Expand the training dataset using data augmentation.
- Apply transfer learning with pretrained ResNet-50.
- Classify healthy and defective wafer images.
- Evaluate model performance.
- Demonstrate image-region predictions using OpenCV.

## 3. Technologies Used

- Python 3.13
- PyTorch
- Torchvision
- ResNet-50
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Pillow

## 4. Dataset

Dataset: Carinthia Semiconductor Defect Dataset

Source: https://zenodo.org/records/10696644

The original dataset contains 4,591 images.

For this project, we selected:

- 500 defective images
- 227 healthy images

Binary classification labels:

- Labels 1–5: Defective
- Label 6: Healthy

Note: The defective category combines multiple defect types. It is not a crack-only classifier.

## 5. Data Augmentation

The training dataset was expanded to 10,000 images using:

- Random rotation
- Horizontal flipping
- Vertical flipping
- Brightness adjustment
- Contrast adjustment
- Gaussian noise injection

Only training images were augmented. Validation and test images remained original.

## 6. Model Architecture

Pretrained ResNet-50 was used through transfer learning.

- Pretrained layers were frozen.
- A new classification head was added.
- ReLU activation was used.
- Dropout was applied to reduce overfitting.
- Two output classes were used.

## 7. Model Performance

### Training Results

| Metric | Result |
|---|---:|
| Training Loss | 0.0025 |
| Training Accuracy | 99.90% |
| Validation Accuracy | 100.00% |

### Test Results

| Metric | Result |
|---|---:|
| Test Accuracy | 99.09% |
| Healthy Precision | 1.00 |
| Healthy Recall | 0.97 |
| Defective Precision | 0.99 |
| Defective Recall | 1.00 |

Test dataset: 110 original images.

These results are from a relatively small test set and should not be interpreted as guaranteed real-world performance.

## 8. OpenCV Demonstration

An experimental webcam demonstration was implemented using OpenCV.

Features:

- Live webcam video capture.
- Overlapping image-region scanning.
- ResNet-50 classification of image regions.
- Red boxes for regions predicted as defective.

Important limitation: These boxes represent patch-level classification predictions, not verified defect localization. The model was trained on SEM wafer imagery, so ordinary webcam footage is not a validated inspection environment.

## 9. Project Structure

```text
Project_5_Defect_Detection/
│
├── src/
│   ├── prepare_dataset.py
│   ├── data_augmentation.py
│   ├── train_resnet.py
│   ├── dataset_loader.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── opencv_detection.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── resnet50_best.pth
│
├── outputs/
│   ├── plots/
│   └── predictions/
│
├── notebooks/
├── README.md
└── requirements.txt
```

## 10. How to Run

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Project_5_Defect_Detection
```

### Step 2: Create a virtual environment

```bash
python -m venv cv_env
```

### Step 3: Activate the environment

Windows PowerShell:

```powershell
.\cv_env\Scripts\Activate.ps1
```

### Step 4: Install dependencies

Install PyTorch and Torchvision using the official PyTorch installation instructions for your system.

Then install the remaining dependencies:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn opencv-python pillow tqdm
```

### Step 5: Prepare the dataset

Download the Carinthia dataset from the source link and place its files in:

```text
data/raw/
```

Then run:

```bash
python src/prepare_dataset.py
python src/data_augmentation.py
```

### Step 6: Train and evaluate

```bash
python src/train_model.py
python src/evaluate_model.py
```

### Step 7: Run the webcam demonstration

```bash
python src/opencv_detection.py
```

Press Q to stop the webcam.

## 11. Future Improvements

- Implement YOLO-based defect localization.
- Train using larger and more diverse wafer datasets.
- Evaluate on additional independent test sets.
- Improve real-time inspection performance.
- Develop a production-ready semiconductor inspection interface.

## 12. Author

FutureAI Internship – Computer Vision Project
