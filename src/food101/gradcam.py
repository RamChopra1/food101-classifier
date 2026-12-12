"""Grad-CAM: which part of the photo made the model choose its answer?

How it works:
1. Run the image through the network and keep the last convolutional feature
   map (for a 224 px input, a 7 x 7 grid of feature channels).
2. Compute the gradient of the predicted class score with respect to that map.
   A large gradient means "changing this feature would change the answer a lot".
3. Average the gradients per channel to get one importance weight per channel,
   then take the weighted sum of channels. Keep only positive evidence (ReLU).
4. Upsample the 7 x 7 heatmap to the image size and overlay it.

Paper: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via
Gradient-based Localization", ICCV 2017.
"""

from __future__ import annotations

import keras
import matplotlib
import numpy as np
import tensorflow as tf

SKIP_AT_INFERENCE = ("augmentation",)


def _feature_layer_index(model: keras.Model) -> int:
    """Index of the last layer that outputs a 4D feature map (batch, h, w, channels)."""
    for i in range(len(model.layers) - 1, 0, -1):
        if len(model.layers[i].output.shape) == 4:
            return i
    raise ValueError("Model has no convolutional feature map")


def gradcam(model: keras.Model, image: np.ndarray, class_index: int | None = None):
    """Return `(heatmap, class_index, probabilities)` for one image.

    `image` is a single (H, W, 3) array of 0-255 pixels. `heatmap` is (h, w)
    with values in 0-1. If `class_index` is None, the top prediction is used.

    Our models are simple chains of layers, so we run them layer by layer.
    Gradients are only recorded after the feature map: recording the whole
    network would keep every intermediate result in memory for no benefit.
    """
    target = _feature_layer_index(model)
    x = tf.convert_to_tensor(image[None].astype("float32"))
    for layer in model.layers[1 : target + 1]:
        if layer.name not in SKIP_AT_INFERENCE:
            x = layer(x, training=False)
    features = x
    with tf.GradientTape(watch_accessed_variables=False) as tape:
        tape.watch(features)
        for layer in model.layers[target + 1 :]:
            x = layer(x, training=False)
        probs = tf.cast(x, tf.float32)
        if class_index is None:
            class_index = int(tf.argmax(probs[0]))
        score = probs[:, class_index]
    grads = tf.cast(tape.gradient(score, features), tf.float32)[0]
    features = tf.cast(features, tf.float32)[0]

    weights = tf.reduce_mean(grads, axis=(0, 1))  # one weight per channel
    cam = tf.nn.relu(tf.reduce_sum(features * weights, axis=-1)).numpy()
    if cam.max() > 0:
        cam /= cam.max()
    return cam, class_index, probs[0].numpy()


def overlay(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a 0-1 heatmap (any size) over a 0-255 image. Returns uint8 RGB."""
    h, w = image.shape[:2]
    resized = tf.image.resize(heatmap[..., None], (h, w), method="bilinear").numpy()[..., 0]
    colored = matplotlib.colormaps["jet"](resized)[..., :3] * 255
    blended = (1 - alpha) * image.astype("float32") + alpha * colored
    return np.clip(blended, 0, 255).astype("uint8")
