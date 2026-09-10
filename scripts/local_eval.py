"""Evaluate the trained model against test_image/holdout/ under two colour
variants (BGR as OpenCV loads it, and RGB) to distinguish a real
colour-channel bug in the inference path from the model simply being
out-of-distribution on other images.

Runs each image through the real inference path (preprocess_image with the
same enhance -> resize pipeline predict_disease.py uses, scale=False to
match the model's own Rescaling(1./255) first layer), once per colour
variant. For each variant it prints overall accuracy, a labelled 3x3
confusion matrix, and mean confidence on correct vs incorrect predictions.

Usage: venv/bin/python scripts/local_eval.py
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from image_enhancer import enhance_image
from predict_disease import load_trained_model

HOLDOUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "test_image", "holdout"
)
TARGET_SIZE = (128, 128)


def load_holdout_paths():
    """Return a list of (image_path, true_label) pairs, one per file in
    each class-named subfolder of test_image/holdout/."""
    samples = []
    for class_name in sorted(os.listdir(HOLDOUT_DIR)):
        class_dir = os.path.join(HOLDOUT_DIR, class_name)
        if not os.path.isdir(class_dir):
            continue
        for fname in sorted(os.listdir(class_dir)):
            samples.append((os.path.join(class_dir, fname), class_name))
    return samples


def preprocess_variant(image_path, convert_to_rgb):
    """Same enhance -> resize pipeline as preprocessing.preprocess_image,
    inlined here so we can toggle the BGR/RGB conversion between the two
    variants without changing the shared production function."""
    enhanced_path = enhance_image(image_path)
    try:
        image = cv2.imread(enhanced_path)
        if image is None:
            return None
        if convert_to_rgb:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, TARGET_SIZE)
        image = image.astype("float32")  # scale=False: raw 0-255, matches predict_disease.py
        return image
    finally:
        if os.path.exists(enhanced_path):
            os.remove(enhanced_path)


def run_variant(model, class_names, samples, convert_to_rgb, label):
    n = len(class_names)
    confusion = np.zeros((n, n), dtype=int)  # rows = true, cols = predicted
    correct_confidences = []
    incorrect_confidences = []

    for image_path, true_label in samples:
        image = preprocess_variant(image_path, convert_to_rgb)
        if image is None:
            print(f"  WARNING: could not read {image_path}, skipping")
            continue
        batch = np.expand_dims(image, axis=0)
        pred = model.predict(batch, verbose=0)[0]
        pred_idx = int(np.argmax(pred))
        true_idx = class_names.index(true_label)
        confidence = float(pred[pred_idx])

        confusion[true_idx, pred_idx] += 1
        if pred_idx == true_idx:
            correct_confidences.append(confidence)
        else:
            incorrect_confidences.append(confidence)

    total = confusion.sum()
    accuracy = np.trace(confusion) / total if total else float("nan")

    print(f"\n=== {label} ===")
    print(f"Accuracy: {accuracy:.4f} ({np.trace(confusion)}/{total})")

    print("\nConfusion matrix (rows = true, cols = predicted):")
    header = "".join(f"{c[:12]:>14}" for c in class_names)
    print(f"{'':>22}{header}")
    for i, row_name in enumerate(class_names):
        row = "".join(f"{confusion[i, j]:>14}" for j in range(n))
        print(f"{row_name[:22]:>22}{row}")

    mean_correct = np.mean(correct_confidences) if correct_confidences else float("nan")
    mean_incorrect = np.mean(incorrect_confidences) if incorrect_confidences else float("nan")
    print(f"\nMean confidence on correct predictions:   {mean_correct:.4f} (n={len(correct_confidences)})")
    print(f"Mean confidence on incorrect predictions: {mean_incorrect:.4f} (n={len(incorrect_confidences)})")

    return accuracy


def main():
    model, class_names = load_trained_model()
    samples = load_holdout_paths()
    print(f"Loaded {len(samples)} holdout images from {HOLDOUT_DIR}")
    print(f"Class order: {class_names}")

    bgr_acc = run_variant(model, class_names, samples, convert_to_rgb=False, label="VARIANT 1: BGR (as OpenCV loads it)")
    rgb_acc = run_variant(model, class_names, samples, convert_to_rgb=True, label="VARIANT 2: RGB (cv2.cvtColor BGR2RGB)")

    print(f"\n=== SUMMARY ===")
    print(f"BGR accuracy: {bgr_acc:.4f}")
    print(f"RGB accuracy: {rgb_acc:.4f}")


if __name__ == "__main__":
    main()
