import numpy as np
import pytest
from PIL import Image

from feature_extractor import FeatureExtractor
from config import EMBEDDING_DIM


@pytest.fixture(scope="module")
def extractor():
    return FeatureExtractor()


def test_single_image(extractor):
    image = Image.new("RGB", (300, 500), "red")
    features = extractor.extract(image)

    assert features.shape == (EMBEDDING_DIM,)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    assert np.linalg.norm(features) > 0


def test_batch_images(extractor):
    images = [
        Image.new("RGB", (300, 500), color)
        for color in ["red", "green", "blue", "white"]
    ]

    features = extractor.extract_batch(images)

    assert features.shape == (4, EMBEDDING_DIM)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()


def test_consistent_features(extractor):
    image = Image.new("RGB", (300, 500), "red")

    first = extractor.extract(image)
    second = extractor.extract(image)

    assert np.allclose(first, second)