from collections import Counter

import numpy as np
import pytest
from conftest import CLASSES, TEST_PER_CLASS, TRAIN_PER_CLASS

from food101 import data


def test_finds_nested_dataset_root(fake_food101):
    root = data.find_dataset_root(fake_food101)
    assert (root / "images").is_dir()
    assert data.read_class_names(root) == CLASSES


def test_missing_dataset_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.find_dataset_root(tmp_path)


def test_train_val_split_is_balanced_and_disjoint(fake_food101):
    root = data.find_dataset_root(fake_food101)
    full = data.read_split(root, "train", CLASSES)
    train, val = data.train_val_split(full, val_fraction=0.2, seed=1)

    assert len(train) + len(val) == len(CLASSES) * TRAIN_PER_CLASS
    assert not set(train.paths) & set(val.paths)
    assert Counter(val.labels) == {i: 2 for i in range(len(CLASSES))}


def test_class_subset_relabels_from_zero(fake_food101):
    root = data.find_dataset_root(fake_food101)
    split = data.read_split(root, "test", CLASSES, classes=["sushi"])
    assert len(split) == TEST_PER_CLASS
    assert set(split.labels) == {0}


def test_dataset_yields_resized_batches(fake_food101):
    out = data.load_food101(fake_food101, image_size=64, batch_size=4, val_fraction=0.2)
    images, labels = next(iter(out["train"]))

    assert images.shape == (4, 64, 64, 3)
    assert images.dtype.name == "float32"
    assert 0.0 <= float(np.min(images)) and float(np.max(images)) <= 255.0
    assert labels.shape == (4,)
    assert out["class_names"] == CLASSES


def test_unknown_class_is_rejected(fake_food101):
    with pytest.raises(ValueError):
        data.load_food101(fake_food101, classes=["not_a_food"])


def test_augmentation_keeps_shape():
    aug = data.build_augmentation()
    batch = np.random.default_rng(0).uniform(0, 255, size=(2, 64, 64, 3)).astype("float32")
    assert aug(batch, training=True).shape == batch.shape


def test_cached_pipeline_matches_uncached(fake_food101):
    root = data.find_dataset_root(fake_food101)
    split = data.read_split(root, "test", CLASSES)
    plain = data.make_dataset(split, image_size=32, batch_size=4)
    cached = data.make_dataset(split, image_size=32, batch_size=4, cache=True)
    for _ in range(2):  # second pass reads from the cache
        for (x1, y1), (x2, y2) in zip(plain, cached, strict=True):
            np.testing.assert_array_equal(x1.numpy(), x2.numpy())
            np.testing.assert_array_equal(y1.numpy(), y2.numpy())
            assert x2.dtype.name == "float32"


def test_cached_training_pipeline_reshuffles(fake_food101):
    out = data.load_food101(fake_food101, image_size=32, batch_size=4, cache=True)
    epoch1 = np.concatenate([y.numpy() for _, y in out["train"]])
    epoch2 = np.concatenate([y.numpy() for _, y in out["train"]])
    assert len(epoch1) == len(epoch2) > 0
    assert not np.array_equal(epoch1, epoch2)
