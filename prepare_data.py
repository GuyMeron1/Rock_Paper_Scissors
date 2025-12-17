import os
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import RandomOverSampler
import pickle

PICKLE_DIR = "pickle files"

# ---------------- CONFIG ----------------
BASE = "itemis_rock_paper_scissors_lizard_spock_train_test/rock_paper_scissors_lizard_spock"
CLASSES = {"rock": 0, "paper": 1, "scissors": 2}  # only these for now

# ---------------- INITIALIZE MEDIAPIPE ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)


# ---------------- EXTRACT LANDMARKS FROM FOLDER ----------------
def extract_from_folder(path, label_name):
    """
    Extract hand landmarks from all images in a folder
    Returns list of rows: [label, x0, y0, z0, x1, y1, z1, ...]
    """
    rows = []
    skip_count = 0
    image_files = [f for f in os.listdir(path) if f.lower().endswith((".jpg", ".png", ".jpeg"))]

    total = len(image_files)
    print(f"  Processing {total} images from {label_name}...")

    for i, filename in enumerate(image_files, start=1):
        img_path = os.path.join(path, filename)
        img = cv2.imread(img_path)
        if img is None:
            skip_count += 1
            continue

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if not result.multi_hand_landmarks:
            skip_count += 1
            continue

        # Extract 21 landmarks (x, y, z each)
        lm = result.multi_hand_landmarks[0]
        row = [CLASSES[label_name]]
        for p in lm.landmark:
            row.extend([p.x, p.y, p.z])
        rows.append(row)

    print(f"  ✓ {label_name}: {len(rows)} images processed, {skip_count} skipped (no hand detected)")
    return rows


# ---------------- BUILD DATAFRAME ----------------
print("=" * 60)
print("EXTRACTING HAND LANDMARKS FROM ALL DATA")
print("=" * 60)

all_rows = []

# Process training data
print("\nProcessing TRAINING data:")
for label in CLASSES.keys():
    folder = os.path.join(BASE, "train", label)
    all_rows.extend(extract_from_folder(folder, label))

# Process test data
print("\nProcessing TEST data:")
for label in CLASSES.keys():
    folder = os.path.join(BASE, "test", label)
    all_rows.extend(extract_from_folder(folder, label))

# Create DataFrame with proper column names
cols = ["label"]
for i in range(21):
    cols += [f"x{i}", f"y{i}", f"z{i}"]

df = pd.DataFrame(all_rows, columns=cols)
print(f"\nTotal samples collected: {len(df)}")
print(f"Feature vector size: 63 (21 landmarks × 3 coordinates)")

# ---------------- SHUFFLE DATA ----------------
print("\n" + "=" * 60)
print("SHUFFLING DATA")
print("=" * 60)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# ---------------- SPLIT DATA (60% / 20% / 20%) ----------------
print("\n" + "=" * 60)
print("SPLITTING INTO TRAIN/VALID/TEST")
print("=" * 60)

train, valid, test = np.split(df, [int(0.6 * len(df)), int(0.8 * len(df))])

print(f"Train set: {len(train)} samples (60%)")
print(f"Validation set: {len(valid)} samples (20%)")
print(f"Test set: {len(test)} samples (20%)")


# ---------------- SCALE & OVERSAMPLE ----------------
def scale_dataset(dataframe, scaler=None, oversample=False, fit=True):
    """
    Scale features and optionally oversample minority classes
    """
    X = dataframe[dataframe.columns[1:]].values
    Y = dataframe["label"].values

    if fit:
        scaler = StandardScaler().fit(X)
    X = scaler.transform(X)

    if oversample:
        print("\nApplying oversampling to training data...")
        print("Training set BEFORE oversampling:")
        unique, counts = np.unique(Y, return_counts=True)
        for cls, count in zip(unique, counts):
            class_name = [k for k, v in CLASSES.items() if v == cls][0]
            print(f"  {class_name}: {count}")

        ros = RandomOverSampler(random_state=42)
        X, Y = ros.fit_resample(X, Y)

        print("\nTraining set AFTER oversampling:")
        unique, counts = np.unique(Y, return_counts=True)
        for cls, count in zip(unique, counts):
            class_name = [k for k, v in CLASSES.items() if v == cls][0]
            print(f"  {class_name}: {count}")

    return X, Y, scaler


print("\n" + "=" * 60)
print("SCALING AND OVERSAMPLING")
print("=" * 60)

# Save original training labels before oversampling for visualization
X_train_original = train[train.columns[1:]].values
Y_train_original = train["label"].values
with open(f"{PICKLE_DIR}/Y_train_original.pkl", "wb") as f:
    pickle.dump(Y_train_original, f)

# Scale and oversample training data
X_train, Y_train, scaler = scale_dataset(train, oversample=True, fit=True)

# Scale validation and test data (no oversampling)
X_valid, Y_valid, _ = scale_dataset(valid, scaler=scaler, fit=False)
X_test, Y_test, _ = scale_dataset(test, scaler=scaler, fit=False)

# ---------------- SAVE ----------------
print("\n" + "=" * 60)
print("SAVING DATA TO PICKLE FILES")
print("=" * 60)

with open(f"{PICKLE_DIR}/X_train.pkl", "wb") as f: pickle.dump(X_train, f)
with open(f"{PICKLE_DIR}/Y_train.pkl", "wb") as f: pickle.dump(Y_train, f)
with open(f"{PICKLE_DIR}/X_valid.pkl", "wb") as f: pickle.dump(X_valid, f)
with open(f"{PICKLE_DIR}/Y_valid.pkl", "wb") as f: pickle.dump(Y_valid, f)
with open(f"{PICKLE_DIR}/X_test.pkl", "wb") as f: pickle.dump(X_test, f)
with open(f"{PICKLE_DIR}/Y_test.pkl", "wb") as f: pickle.dump(Y_test, f)
with open(f"{PICKLE_DIR}/scaler.pkl", "wb") as f: pickle.dump(scaler, f)

print("✓ All files saved successfully")

print("\n" + "=" * 60)
print("DATA PREPARATION COMPLETE!")
print("=" * 60)
print(f"Train: {len(X_train)} samples (after oversampling)")
print(f"Validation: {len(X_valid)} samples")
print(f"Test: {len(X_test)} samples")
print(f"Features per image: {X_train.shape[1]}")
print("=" * 60)

# Close MediaPipe
hands.close()