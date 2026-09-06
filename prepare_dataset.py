import json
import os

import numpy as np
from sklearn.model_selection import train_test_split

from preprocessing import preprocess_image

DATASET_DIR = "dataset"


def prepare_data():
    X = []
    y = []
    labels = {}

    # Sort so class-index assignment is deterministic across machines
    # instead of depending on filesystem/os.listdir order, and skip any
    # stray non-directory entries (e.g. .DS_Store) in dataset/.
    class_names = sorted(
        name for name in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, name))
    )

    for idx, class_name in enumerate(class_names):
        labels[idx] = class_name
        class_dir = os.path.join(DATASET_DIR, class_name)
        for img_name in sorted(os.listdir(class_dir)):
            img_path = os.path.join(class_dir, img_name)
            image = preprocess_image(img_path)
            if image is not None:
                X.append(image)
                y.append(idx)

    # Save label mapping
    with open("label_map.json", "w") as f:
        json.dump(labels, f)

    return np.array(X), np.array(y)


if __name__ == "__main__":
    X, y = prepare_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Save as .npy files for model training. X is already scaled to [0, 1]
    # by preprocess_image() -- train_model.py must not scale it again.
    np.save("X_train.npy", X_train)
    np.save("X_test.npy", X_test)
    np.save("y_train.npy", y_train)
    np.save("y_test.npy", y_test)

    print("✅ Dataset prepared and saved!")
