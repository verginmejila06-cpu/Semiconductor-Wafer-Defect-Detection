
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# --------------------------------
# PATH CONFIGURATION
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CSV_PATH = PROJECT_ROOT / "data" / "raw" / "carinthia.csv"
IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "images"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

# Reproducible selection
RANDOM_STATE = 42
DEFECTIVE_LIMIT = 500

# --------------------------------
# LOAD DATASET
# --------------------------------

print("Loading Carinthia dataset...")

df = pd.read_csv(CSV_PATH, sep=";")

print("Total records:", len(df))

# --------------------------------
# CREATE BINARY LABELS
# --------------------------------

# Labels 1-5 = Defective
# Label 6 = Healthy

df["class_name"] = df["label"].apply(
    lambda label: "Healthy" if int(label) == 6 else "Defective"
)

print("\nOriginal class distribution:")
print(df["class_name"].value_counts())

# --------------------------------
# SELECT IMAGES
# --------------------------------

healthy = df[df["class_name"] == "Healthy"].copy()

defective = df[df["class_name"] == "Defective"].copy()

defective = defective.sample(
    n=min(DEFECTIVE_LIMIT, len(defective)),
    random_state=RANDOM_STATE
)

selected = pd.concat(
    [healthy, defective],
    ignore_index=True
)

# --------------------------------
# VERIFY IMAGE FILES
# --------------------------------

selected["image_path"] = selected["file_name"].apply(
    lambda name: str(IMAGE_DIR / name)
)

selected["file_exists"] = selected["image_path"].apply(
    lambda path: Path(path).is_file()
)

missing = selected[~selected["file_exists"]]

if not missing.empty:
    raise FileNotFoundError(
        f"{len(missing)} selected images are missing."
    )

selected = selected.drop(columns=["file_exists"])

# --------------------------------
# TRAIN / VALIDATION / TEST SPLIT
# --------------------------------

train_df, temp_df = train_test_split(
    selected,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=selected["class_name"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=temp_df["class_name"]
)

# --------------------------------
# SAVE CSV FILES
# --------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

# --------------------------------
# DISPLAY RESULTS
# --------------------------------

print("\nDataset preparation completed!")

print("\nTraining images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))

print("\nTraining distribution:")
print(train_df["class_name"].value_counts())

print("\nValidation distribution:")
print(val_df["class_name"].value_counts())

print("\nTesting distribution:")
print(test_df["class_name"].value_counts())

print("\nCSV files saved in:", OUTPUT_DIR)
