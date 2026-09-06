"""Single source of truth for turning an image file into a model input.

Both prepare_dataset.py (training) and predict_disease.py (inference) call
preprocess_image() so the model is trained on exactly the same
transformation it sees at inference time. Previously training used a plain
cv2.resize while inference additionally denoised and sharpened the image
first (via image_enhancer.enhance_image) -- the model had never seen a
denoised/sharpened image during training. This module applies the
enhancement step in both places instead of removing it, since it is
intended to help with noisy real-world (phone camera) photos.
"""
import os

import cv2

from image_enhancer import enhance_image

TARGET_SIZE = (128, 128)


def preprocess_image(image_path, target_size=TARGET_SIZE):
    """Load an image from disk and return a (H, W, 3) float32 array scaled
    to [0, 1], after the same enhance -> resize -> scale pipeline used for
    both training and inference.

    Returns None if the image could not be read (e.g. a corrupt file).
    """
    enhanced_path = enhance_image(image_path)
    try:
        image = cv2.imread(enhanced_path)
        if image is None:
            return None
        image = cv2.resize(image, target_size)
        image = image.astype("float32") / 255.0
        return image
    finally:
        if os.path.exists(enhanced_path):
            os.remove(enhanced_path)
