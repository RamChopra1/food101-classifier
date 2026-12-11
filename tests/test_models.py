import numpy as np
import pytest

from food101 import models

NUM_CLASSES = 5


def _predict(model, size):
    x = np.random.default_rng(0).uniform(0, 255, (2, size, size, 3)).astype("float32")
    return model.predict(x, verbose=0)


def test_baseline_outputs_probabilities():
    model = models.build_baseline_cnn(NUM_CLASSES, image_size=64)
    probs = _predict(model, 64)
    assert probs.shape == (2, NUM_CLASSES)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-5)


@pytest.mark.parametrize("backbone", sorted(models.BACKBONES))
def test_transfer_model_starts_with_frozen_backbone(backbone):
    model, base = models.build_transfer_model(backbone, NUM_CLASSES, image_size=64, weights=None)
    assert not base.trainable
    # Only the new head (one Dense layer: kernel + bias) is trainable.
    assert len(model.trainable_weights) == 2
    assert _predict(model, 64).shape == (2, NUM_CLASSES)


def test_unfreeze_top_keeps_early_layers_and_batchnorm_frozen():
    _, base = models.build_transfer_model("mobilenetv3large", NUM_CLASSES, 64, weights=None)
    n = models.unfreeze_top(base, fraction=0.3)
    assert 0 < n < len(base.layers)
    assert not base.layers[1].trainable
    assert not any(
        layer.trainable for layer in base.layers if layer.__class__.__name__ == "BatchNormalization"
    )


def test_unknown_backbone():
    with pytest.raises(ValueError):
        models.build_model("resnet9000", NUM_CLASSES)
