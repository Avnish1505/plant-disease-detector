import json
import os
import time

import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model

from preprocessing import preprocess_image
from suggestions import get_suggestion

MODEL_PATH = "models/plant_disease_model.h5"
LABEL_MAP_PATH = "label_map.json"


class ModelNotTrainedError(RuntimeError):
    """Raised when models/plant_disease_model.h5 has not been produced yet."""


def load_class_names():
    """Return class names ordered by their integer label-map key, so index
    order matches the order the model was trained on (and therefore its
    output order), instead of a separately hardcoded list that can drift
    out of sync with label_map.json.
    """
    with open(LABEL_MAP_PATH, "r") as f:
        label_map = json.load(f)
    return [label_map[str(i)] for i in sorted(int(k) for k in label_map)]


@st.cache_resource(show_spinner="Loading trained model...")
def load_trained_model():
    """Load the trained model once per app session and validate that its
    output size matches label_map.json. Raises instead of crashing the
    whole app at import time -- callers (app.py) decide how to show that.
    """
    if not os.path.exists(MODEL_PATH):
        raise ModelNotTrainedError(
            f"No trained model found at '{MODEL_PATH}'. Run `python train_model.py` "
            "first (after `python prepare_dataset.py`) to train and save it."
        )

    model = load_model(MODEL_PATH)
    class_names = load_class_names()
    output_size = model.output_shape[-1]

    if len(class_names) != output_size:
        raise ValueError(
            f"label_map.json defines {len(class_names)} classes but the "
            f"model's output layer has {output_size} units. Regenerate "
            "label_map.json (python prepare_dataset.py) and retrain the "
            "model (python train_model.py) so the two agree."
        )

    return model, class_names


def predict_disease(image_path):
    """Returns (predicted_class, suggestion, confidence, probabilities, latency_seconds).

    confidence is float(np.max(prediction)) -- the model's probability for
    its own top pick. probabilities is a {class_name: float} dict for all
    classes, in label_map.json order, so callers can render a full
    per-class breakdown rather than just the winning class. latency_seconds
    times model.predict() only (not preprocessing/file I/O), via
    time.perf_counter.
    """
    model, class_names = load_trained_model()

    # Preprocess exactly as done for training data (see preprocessing.py).
    # scale=False: this model has its own Rescaling(1./255) first layer and
    # expects raw 0-255 input.
    image = preprocess_image(image_path, scale=False)
    if image is None:
        raise ValueError(f"Could not read image at '{image_path}'.")
    image = np.expand_dims(image, axis=0)

    start = time.perf_counter()
    prediction = model.predict(image)[0]
    latency_seconds = time.perf_counter() - start

    predicted_idx = int(np.argmax(prediction))
    predicted_class = class_names[predicted_idx]
    confidence = float(prediction[predicted_idx])
    suggestion = get_suggestion(predicted_class)
    probabilities = {name: float(p) for name, p in zip(class_names, prediction)}

    return predicted_class, suggestion, confidence, probabilities, latency_seconds
