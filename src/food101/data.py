"""Data loading for Food-101.

The official Food-101 release looks like this:

    food-101/
    ├── images/<class_name>/<image_id>.jpg
    └── meta/
        ├── classes.txt   # one class name per line, e.g. "apple_pie"
        ├── train.txt     # one image per line, e.g. "apple_pie/1005649" (no extension)
        └── test.txt

This module finds that folder (wherever the download put it), reads the official
train/test split, carves a validation set out of the training images, and builds
fast `tf.data` pipelines for training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE


@dataclass
class Split:
    """Image file paths and integer labels for one part of the dataset."""

    paths: list[str]
    labels: list[int]

    def __len__(self) -> int:
        return len(self.paths)


def find_dataset_root(base: str | Path) -> Path:
    """Return the folder that contains `images/` and `meta/classes.txt`.

    Kaggle and other mirrors nest the dataset at different depths
    (for example `food-101/food-101/`), so we search for it instead of
    hard-coding a path.
    """
    base = Path(base)
    for classes_file in sorted(base.rglob("meta/classes.txt")):
        root = classes_file.parent.parent
        if (root / "images").is_dir():
            return root
    raise FileNotFoundError(
        f"Could not find a Food-101 folder (with images/ and meta/classes.txt) under {base}"
    )


def read_class_names(root: Path) -> list[str]:
    """Class names in the official order. The index in this list is the label."""
    lines = (root / "meta" / "classes.txt").read_text().splitlines()
    return [line.strip() for line in lines if line.strip()]


def read_split(
    root: Path, split: str, class_names: list[str], classes: list[str] | None = None
) -> Split:
    """Read the official `train` or `test` split.

    `classes` optionally keeps only some classes, which is handy for quick
    experiments on a laptop. Labels are re-numbered to 0..len(classes)-1.
    """
    keep = classes or class_names
    label_of = {name: i for i, name in enumerate(keep)}
    paths, labels = [], []
    for line in (root / "meta" / f"{split}.txt").read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        class_name = line.split("/")[0]
        if class_name in label_of:
            paths.append(str(root / "images" / f"{line}.jpg"))
            labels.append(label_of[class_name])
    return Split(paths, labels)


def train_val_split(split: Split, val_fraction: float = 0.1, seed: int = 42) -> tuple[Split, Split]:
    """Split training images into train and validation, keeping every class balanced.

    We tune the model on the validation set and touch the official test set only
    once at the end, so the final test score is an honest estimate.
    """
    rng = np.random.default_rng(seed)
    labels = np.array(split.labels)
    paths = np.array(split.paths)
    train_idx, val_idx = [], []
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        rng.shuffle(idx)
        n_val = max(1, round(len(idx) * val_fraction))
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])
    train_idx, val_idx = np.array(train_idx), np.array(val_idx)
    rng.shuffle(train_idx)
    return (
        Split(paths[train_idx].tolist(), labels[train_idx].tolist()),
        Split(paths[val_idx].tolist(), labels[val_idx].tolist()),
    )


def load_image(path: tf.Tensor, image_size: int) -> tf.Tensor:
    """Read a JPEG and resize it to a square `image_size` x `image_size` image.

    Pixel values stay in 0-255 as float32. Each model does its own scaling,
    because pretrained Keras models expect their own preprocessing.
    """
    image = tf.io.read_file(path)
    image = tf.io.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, (image_size, image_size), antialias=True)
    return image


def make_dataset(
    split: Split,
    image_size: int = 224,
    batch_size: int = 32,
    training: bool = False,
    seed: int = 42,
    cache: bool = False,
) -> tf.data.Dataset:
    """Build a `tf.data` pipeline that yields `(images, labels)` batches.

    - Shuffles only the training data.
    - Decodes images in parallel (`num_parallel_calls`).
    - `cache=True` keeps the decoded, resized images in RAM after the first
      epoch. Decoding JPEGs is the slowest step (about 100 images/second on a
      small Kaggle CPU), so every epoch after the first becomes much faster.
      Images are stored as uint8 (1 byte per value instead of 4) to fit in
      memory: 224 x 224 x 3 bytes x 68k training images is about 10 GB.
    - `prefetch` prepares the next batch while the GPU works on the current one.
    """
    ds = tf.data.Dataset.from_tensor_slices((split.paths, split.labels))
    if training:
        # Shuffle file order once up front, so the cache isn't sorted by class.
        ds = ds.shuffle(len(split), seed=seed, reshuffle_each_iteration=not cache)
    ds = ds.map(
        lambda p, y: (tf.cast(tf.round(load_image(p, image_size)), tf.uint8), y),
        num_parallel_calls=AUTOTUNE,
        deterministic=not training,
    )
    if cache:
        ds = ds.cache()
        if training:
            # Reshuffle every epoch from the cached images.
            ds = ds.shuffle(4096, seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size, drop_remainder=training)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def build_augmentation(seed: int = 42) -> tf.keras.Sequential:
    """Random changes applied to training images only.

    Augmentation shows the model slightly different versions of each photo every
    epoch, which reduces overfitting. These are Keras layers, so they run on the
    GPU and are automatically switched off at prediction time.
    """
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.1, seed=seed),
            tf.keras.layers.RandomZoom(0.15, seed=seed),
            tf.keras.layers.RandomContrast(0.15, seed=seed),
        ],
        name="augmentation",
    )


def load_food101(
    base: str | Path,
    image_size: int = 224,
    batch_size: int = 32,
    val_fraction: float = 0.1,
    classes: list[str] | None = None,
    seed: int = 42,
    cache: bool = False,
) -> dict:
    """One call that returns everything training needs.

    `cache` applies to train and validation, which are read every epoch. The
    test set is read once, so it is never cached.

    Returns a dict with `train`, `val` and `test` datasets, the `class_names`,
    and the raw `splits` (useful for plots and error analysis).
    """
    root = find_dataset_root(base)
    class_names = read_class_names(root)
    if classes:
        unknown = set(classes) - set(class_names)
        if unknown:
            raise ValueError(f"Unknown classes: {sorted(unknown)}")
    full_train = read_split(root, "train", class_names, classes)
    test = read_split(root, "test", class_names, classes)
    train, val = train_val_split(full_train, val_fraction, seed)
    return {
        "train": make_dataset(train, image_size, batch_size, True, seed, cache),
        "val": make_dataset(val, image_size, batch_size, cache=cache),
        "test": make_dataset(test, image_size, batch_size),
        "class_names": classes or class_names,
        "splits": {"train": train, "val": val, "test": test},
        "root": root,
    }
