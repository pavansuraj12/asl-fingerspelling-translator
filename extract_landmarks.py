"""
extract_landmarks.py
--------------------
Extracts MediaPipe hand landmarks from ASL Alphabet and Digits image datasets.
Saves processed landmarks to landmarks_data.pkl for training.

Usage:
    python extract_landmarks.py
"""

import os
import cv2
import numpy as np
import mediapipe as mp
import pickle
from tqdm import tqdm
import matplotlib.pyplot as plt
from collections import Counter

# ── MediaPipe setup ──────────────────────────────────────────────────────────
mp_hands    = mp.solutions.hands
mp_drawing  = mp.solutions.drawing_utils
hands       = mp_hands.Hands(
    static_image_mode        = True,
    max_num_hands            = 1,
    min_detection_confidence = 0.3
)

# ── Dataset paths (edit if your folder names differ) ─────────────────────────
ALPHABET_DIR = "asl_alphabet/asl_alphabet_train/asl_alphabet_train"
DIGITS_DIR   = "asl_digits/Train_Nums"
OUTPUT_FILE  = "landmarks_data.pkl"

# ── Labels to skip (not real signs) ──────────────────────────────────────────
SKIP_LABELS = {"del", "nothing", "space"}


def extract_landmarks_from_image(image_path):
    """
    Reads an image, runs MediaPipe Hands, returns a flattened
    array of 63 values (21 landmarks × 3: x, y, z) or None
    if no hand is detected.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if not results.multi_hand_landmarks:
        return None

    hand_landmarks = results.multi_hand_landmarks[0]

    # Normalize relative to wrist (landmark 0)
    wrist = hand_landmarks.landmark[0]
    landmarks = []
    for lm in hand_landmarks.landmark:
        landmarks.extend([
            lm.x - wrist.x,
            lm.y - wrist.y,
            lm.z - wrist.z
        ])

    return np.array(landmarks, dtype=np.float32)


def load_dataset(dataset_dir, label_prefix=""):
    """
    Walks through a dataset directory where each subdirectory
    is a class label containing image files.
    Returns (data, labels) lists.
    """
    data   = []
    labels = []
    failed = 0

    class_dirs = sorted([
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    ])

    print(f"\nProcessing: {dataset_dir}")
    print(f"Found {len(class_dirs)} classes: {class_dirs}\n")

    for class_name in class_dirs:
        label = class_name.lower().strip()

        if label in SKIP_LABELS:
            print(f"  Skipping label: {label}")
            continue

        class_path = os.path.join(dataset_dir, class_name)
        image_files = [
            f for f in os.listdir(class_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        class_data   = []
        class_labels = []

        for img_file in tqdm(image_files, desc=f"  {label_prefix}{label}", leave=False):
            img_path   = os.path.join(class_path, img_file)
            landmarks  = extract_landmarks_from_image(img_path)

            if landmarks is not None:
                class_data.append(landmarks)
                class_labels.append(f"{label_prefix}{label}" if label_prefix else label)
            else:
                failed += 1

        data.extend(class_data)
        labels.extend(class_labels)
        print(f"  ✓ {label_prefix}{label}: {len(class_data)} / {len(image_files)} images processed")

    return data, labels, failed


def plot_class_distribution(labels, title="Class Distribution", save_path="class_distribution.png"):
    """Plots and saves a bar chart of class label counts."""
    counter = Counter(labels)
    classes = sorted(counter.keys())
    counts  = [counter[c] for c in classes]

    plt.figure(figsize=(20, 5))
    plt.bar(classes, counts, color="steelblue", edgecolor="black", linewidth=0.5)
    plt.title(title, fontsize=14)
    plt.xlabel("Class Label")
    plt.ylabel("Sample Count")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Distribution plot saved → {save_path}")


def main():
    all_data   = []
    all_labels = []
    total_fail = 0

    # ── Process ASL Alphabet ─────────────────────────────────────────────────
    if os.path.exists(ALPHABET_DIR):
        data, labels, failed = load_dataset(ALPHABET_DIR)
        all_data.extend(data)
        all_labels.extend(labels)
        total_fail += failed
        print(f"\n  Alphabet total: {len(data)} samples, {failed} failed detections")
    else:
        print(f"WARNING: Alphabet directory not found → {ALPHABET_DIR}")

    # ── Process ASL Digits ───────────────────────────────────────────────────
    if os.path.exists(DIGITS_DIR):
        data, labels, failed = load_dataset(DIGITS_DIR)
        all_data.extend(data)
        all_labels.extend(labels)
        total_fail += failed
        print(f"\n  Digits total: {len(data)} samples, {failed} failed detections")
    else:
        print(f"WARNING: Digits directory not found → {DIGITS_DIR}")

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n{'─'*50}")
    print(f"Total samples collected : {len(all_data)}")
    print(f"Total failed detections : {total_fail}")
    print(f"Unique classes          : {len(set(all_labels))}")
    print(f"Classes                 : {sorted(set(all_labels))}")
    print(f"{'─'*50}\n")

    # ── Save ─────────────────────────────────────────────────────────────────
    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump({"data": all_data, "labels": all_labels}, f)
    print(f"Landmarks saved → {OUTPUT_FILE}")

    # ── Plot distribution ────────────────────────────────────────────────────
    plot_class_distribution(all_labels)

    hands.close()


if __name__ == "__main__":
    main()
