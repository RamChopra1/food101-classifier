"""Shared test fixtures.

`fake_food101` builds a tiny dataset on disk with the same layout as the real
Food-101 download, so tests run in seconds without the 5 GB dataset.
"""

import numpy as np
import pytest
from PIL import Image

CLASSES = ["apple_pie", "pizza", "sushi"]
TRAIN_PER_CLASS = 10
TEST_PER_CLASS = 4


@pytest.fixture
def fake_food101(tmp_path):
    root = tmp_path / "download" / "food-101" / "food-101"  # nested like Kaggle mirrors
    (root / "meta").mkdir(parents=True)
    rng = np.random.default_rng(0)
    train_lines, test_lines = [], []
    for name in CLASSES:
        (root / "images" / name).mkdir(parents=True)
        for i in range(TRAIN_PER_CLASS + TEST_PER_CLASS):
            h, w = rng.integers(200, 512, size=2)
            pixels = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(root / "images" / name / f"{i}.jpg")
            (train_lines if i < TRAIN_PER_CLASS else test_lines).append(f"{name}/{i}")
    (root / "meta" / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    (root / "meta" / "train.txt").write_text("\n".join(train_lines) + "\n")
    (root / "meta" / "test.txt").write_text("\n".join(test_lines) + "\n")
    return tmp_path / "download"
