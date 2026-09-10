"""Grad-CAM explanation overlay for the MobileNetV2-based plant disease
model.

The model is a Sequential stack: preprocessing/augmentation layers, then
the MobileNetV2 base as a single *nested* Functional layer, then a
classification head (see train_model.py / models/plant_disease_model.h5
architecture). The MobileNetV2 base's own conv layers are therefore not
visible in model.layers -- a flat search would find zero Conv2D layers,
so _find_last_conv_layer() recurses into any nested sub-model (anything
with its own .layers). For this architecture it resolves to MobileNetV2's
"Conv_1" (the 1x1 conv right before the final BatchNorm/ReLU, output
shape (None, 4, 4, 1280)).

Building the Grad-CAM sub-model is also non-trivial here: the outer
Sequential model, when loaded from disk, has no valid `.output` tensor
until it's been invoked via the functional __call__ (a Keras 3 quirk --
model.predict()/predict_on_batch() don't register that call node, so
`model.output` raises "has never been called"). And the MobileNetV2 base
has internal skip connections (Add layers combining several earlier
layers by reference), so its ~150 internal layers can't just be replayed
as a flat list either -- doing so would silently produce a numerically
wrong graph. The MobileNetV2 base itself, though, is a proper Functional
model built with an explicit Input tensor (as tf.keras.applications
constructs it), so *its* `.input` / `.output` / any internal layer's
`.output` are all valid immediately, with correct topology.

The approach: split the outer model's layers into "before the nested
base", "the base itself", and "after the base". Build a small Functional
sub-model scoped to just the base (input -> [last conv output, base
output]) using the base's own valid .input/.output. Then eagerly replay
the (topologically simple, linear) pre- and post-base layers by hand
inside a GradientTape, calling into the base sub-model in between. All of
this stays inside one GradientTape so autodiff can trace the whole path
from the target conv layer's output to the class score.
"""
import cv2
import numpy as np
import tensorflow as tf


def _find_last_conv_layer(model):
    """Return the last Conv2D layer in `model`, searching into nested
    Functional/Sequential sub-models. Returns None if none is found."""
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer
        if hasattr(layer, "layers") and layer.layers:
            found = _find_last_conv_layer(layer)
            if found is not None:
                return found
    return None


def _contains_layer(container, target_layer):
    for layer in container.layers:
        if layer is target_layer:
            return True
        if hasattr(layer, "layers") and layer.layers and _contains_layer(layer, target_layer):
            return True
    return False


def _find_top_level_container(model, target_layer):
    """Return the entry in model.layers that either *is* target_layer, or
    (transitively) contains it -- so the caller can split model.layers
    into layers-before / the-container-itself / layers-after, and replay
    the outer chain eagerly around a sub-model scoped to the container."""
    for layer in model.layers:
        if layer is target_layer:
            return layer
        if hasattr(layer, "layers") and layer.layers and _contains_layer(layer, target_layer):
            return layer
    return None


def compute_gradcam(model, image_batch, class_index, alpha=0.4):
    """image_batch: (1, H, W, 3) float32 array -- the same preprocessed
    input passed to model.predict() (raw 0-255 for this model, matching
    predict_disease.py's scale=False path). class_index: which class's
    score to explain (typically the predicted class).

    Returns a (H, W, 3) uint8 RGB array: the original image with the
    Grad-CAM heatmap overlaid.
    """
    conv_layer = _find_last_conv_layer(model)
    if conv_layer is None:
        raise ValueError("No Conv2D layer found in the model, including nested sub-models.")
    print(f"Grad-CAM target layer: '{conv_layer.name}' ({type(conv_layer).__name__}), "
          f"output shape {conv_layer.output.shape}")

    container = _find_top_level_container(model, conv_layer)
    if container is None:
        raise ValueError("Could not locate the top-level layer containing the target conv layer.")

    top_layers = model.layers
    container_idx = top_layers.index(container)
    pre_layers = top_layers[:container_idx]
    post_layers = top_layers[container_idx + 1:]

    image_tensor = tf.convert_to_tensor(image_batch, dtype=tf.float32)

    if container is conv_layer:
        sub_model = None  # conv layer sits directly at the top level, no nesting
    else:
        sub_model = tf.keras.Model(inputs=container.input, outputs=[conv_layer.output, container.output])

    with tf.GradientTape() as tape:
        x = image_tensor
        for layer in pre_layers:
            x = layer(x, training=False)

        if sub_model is not None:
            conv_output, container_output = sub_model(x, training=False)
        else:
            conv_output = container(x, training=False)
            container_output = conv_output

        tape.watch(conv_output)

        y = container_output
        for layer in post_layers:
            y = layer(y, training=False)

        class_output = y[:, class_index]

    grads = tape.gradient(class_output, conv_output)
    if grads is None:
        raise ValueError(
            "Gradient of the class output w.r.t. the conv layer output is None -- "
            "Grad-CAM cannot be computed for this graph."
        )

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  # (channels,)
    conv_output = conv_output[0]  # (h, w, channels)
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()

    h, w = image_batch.shape[1], image_batch.shape[2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)  # BGR
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    original = np.uint8(np.clip(image_batch[0], 0, 255))
    overlay = cv2.addWeighted(original, 1 - alpha, heatmap_color, alpha, 0)
    return overlay


def explain_prediction(model, preprocessed_image, class_index, alpha=0.4):
    """Convenience wrapper: preprocessed_image is the (H, W, 3) float32
    array returned by preprocessing.preprocess_image(..., scale=False)
    (not yet batch-expanded). Returns the Grad-CAM overlay as a
    (H, W, 3) uint8 RGB array.
    """
    image_batch = np.expand_dims(preprocessed_image, axis=0)
    return compute_gradcam(model, image_batch, class_index, alpha=alpha)
