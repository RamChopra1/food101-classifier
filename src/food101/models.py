"""Model architectures.

Two families:

1. `build_baseline_cnn`: a convolutional network trained from scratch. It shows
   how far plain CNN building blocks get you, and sets the bar the pretrained
   models must beat.
2. `build_transfer_model`: a network pretrained on ImageNet (1.2M photos, 1,000
   classes) with a new classifier head for our 101 foods. We first train only
   the head, then "fine-tune" the top of the pretrained network.

All models take raw pixels in 0-255. Each one does its own scaling inside the
model, so the deployed app never has to remember which preprocessing to apply.
"""

from __future__ import annotations

import keras
from keras import layers

# name -> Keras application class. All three include their own preprocessing
# layer, so they accept 0-255 pixels directly.
BACKBONES = {
    "mobilenetv3large": keras.applications.MobileNetV3Large,
    "efficientnetv2b0": keras.applications.EfficientNetV2B0,
    "convnexttiny": keras.applications.ConvNeXtTiny,
}


def _classifier_head(x, num_classes: int, dropout: float):
    x = layers.GlobalAveragePooling2D(name="avg_pool")(x)
    x = layers.Dropout(dropout, name="head_dropout")(x)
    # float32 output keeps the softmax numerically stable under mixed precision.
    return layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(x)


def _conv_block(x, filters: int, name: str):
    """Two 3x3 convolutions (each followed by batch norm + ReLU), then 2x2 max pooling.

    - Convolutions learn local patterns (edges, then textures, then shapes).
    - Batch normalization keeps activations in a stable range, so training is faster.
    - Max pooling halves the width and height, so later layers see a larger area.
    """
    for i in (1, 2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv{i}")(x)
        x = layers.BatchNormalization(name=f"{name}_bn{i}")(x)
        x = layers.Activation("relu", name=f"{name}_relu{i}")(x)
    return layers.MaxPooling2D(name=f"{name}_pool")(x)


def build_baseline_cnn(
    num_classes: int,
    image_size: int = 224,
    augmentation: keras.Layer | None = None,
    filters: tuple[int, ...] = (32, 64, 128, 256),
    dropout: float = 0.4,
) -> keras.Model:
    """A VGG-style CNN trained from scratch."""
    inputs = keras.Input((image_size, image_size, 3), name="image")
    x = augmentation(inputs) if augmentation is not None else inputs
    x = layers.Rescaling(1.0 / 255, name="rescale")(x)
    for i, f in enumerate(filters, start=1):
        x = _conv_block(x, f, name=f"block{i}")
    outputs = _classifier_head(x, num_classes, dropout)
    return keras.Model(inputs, outputs, name="baseline_cnn")


def build_transfer_model(
    backbone: str,
    num_classes: int,
    image_size: int = 224,
    augmentation: keras.Layer | None = None,
    dropout: float = 0.3,
    weights: str | None = "imagenet",
) -> tuple[keras.Model, keras.Model]:
    """A pretrained backbone with a new classifier head.

    Returns `(model, base)`. The backbone (`base`) starts frozen, so the first
    phase of training only updates the new head.
    """
    if backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone {backbone!r}. Choose from {sorted(BACKBONES)}")
    base = BACKBONES[backbone](
        include_top=False, weights=weights, input_shape=(image_size, image_size, 3)
    )
    base.trainable = False

    inputs = keras.Input((image_size, image_size, 3), name="image")
    x = augmentation(inputs) if augmentation is not None else inputs
    # training=False keeps the backbone's batch-norm layers in inference mode,
    # even after we unfreeze it. Otherwise fine-tuning would wreck the
    # pretrained statistics in the first few steps.
    x = base(x, training=False)
    outputs = _classifier_head(x, num_classes, dropout)
    return keras.Model(inputs, outputs, name=f"{backbone}_transfer"), base


def unfreeze_top(base: keras.Model, fraction: float = 0.3) -> int:
    """Unfreeze the top `fraction` of the backbone's layers for fine-tuning.

    Early layers detect generic features (edges, colors) that suit any photo,
    so we keep them frozen. Later layers detect more task-specific shapes, so
    adapting them to food helps. Batch-norm layers stay frozen.
    Returns the number of trainable layers.
    """
    base.trainable = True
    cutoff = int(len(base.layers) * (1 - fraction))
    trainable = 0
    for i, layer in enumerate(base.layers):
        layer.trainable = i >= cutoff and not isinstance(layer, layers.BatchNormalization)
        trainable += layer.trainable
    return trainable


def build_model(
    name: str,
    num_classes: int,
    image_size: int = 224,
    augmentation: keras.Layer | None = None,
    dropout: float = 0.3,
    weights: str | None = "imagenet",
) -> tuple[keras.Model, keras.Model | None]:
    """Build any model by name. Returns `(model, base)`; `base` is None for the baseline."""
    if name == "baseline":
        return build_baseline_cnn(num_classes, image_size, augmentation, dropout=dropout), None
    return build_transfer_model(name, num_classes, image_size, augmentation, dropout, weights)
