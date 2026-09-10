"""Single source of truth for turning an image file into a model input.

Both prepare_dataset.py (training) and predict_disease.py (inference) call
preprocess_image() so the model is trained on exactly the same
transformation it sees at inference time. Previously training used a plain
cv2.resize while inference additionally denoised and sharpened the image
first (via image_enhancer.enhance_image) -- the model had never seen a
denoised/sharpened image during training. This module applies the
enhancement step in both places instead of removing it, since it is
intended to help with noisy real-world (phone camera) photos.

cv2.imread() loads BGR channel order, but the MobileNetV2-based model
(trained on Colab, where image loading is RGB) expects RGB. Confirmed via
scripts/local_eval.py on a 30-image PlantVillage holdout set: RGB accuracy
(0.867) was clearly higher than BGR (0.800), with the same misclassified
images swinging direction as evidence. This module converts to RGB right
after loading so both training and inference agree.
"""
import os

import cv2

from image_enhancer import enhance_image

TARGET_SIZE = (128, 128)


def preprocess_image(image_path, target_size=TARGET_SIZE, scale=True):
    """Load an image from disk and return a (H, W, 3) float32 array, after
    the same enhance -> resize pipeline used for both training and
    inference.

    scale: if True (the default, used by prepare_dataset.py to build
    training arrays for the from-scratch CNN in train_model.py), pixel
    values are additionally scaled to [0, 1]. predict_disease.py passes
    scale=False because the current model (MobileNetV2-based) has its own
    Rescaling(1./255) layer as its first layer and expects raw 0-255
    input -- scaling here too would double-normalize.

    Returns None if the image could not be read (e.g. a corrupt file).
    """
    enhanced_path = enhance_image(image_path)
    try:
        image = cv2.imread(enhanced_path)
        if image is None:
            return None
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, target_size)
        image = image.astype("float32")
        if scale:
            image = image / 255.0
        return image
    finally:
        if os.path.exists(enhanced_path):
            os.remove(enhanced_path)
