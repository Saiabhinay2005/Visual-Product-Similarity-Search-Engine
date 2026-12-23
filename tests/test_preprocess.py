import pytest
import torch
from PIL import Image

from preprocess import prepare_image, preprocess_image
from config import IMAGE_SIZE


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P"])
def test_image_modes(mode):
    image = Image.new(mode, (300, 500))
    result = prepare_image(image)

    assert result.mode == "RGB"
    assert result.size == (IMAGE_SIZE, IMAGE_SIZE)


@pytest.mark.parametrize("size", [
    (1080, 1440),
    (1440, 1080),
    (224, 224),
    (50, 50),
    (4000, 100),
    (1, 10000),
    (10000, 1)
])
def test_image_dimensions(size):
    image = Image.new("RGB", size)
    tensor = preprocess_image(image)

    assert tensor.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()


def test_transparent_image():
    image = Image.new("RGBA", (224, 224), (0, 0, 0, 0))
    result = prepare_image(image)

    assert result.getpixel((100, 100)) == (255, 255, 255)


def test_aspect_ratio():
    image = Image.new("RGB", (100, 200), "red")
    result = prepare_image(image)

    assert result.getpixel((0, 100)) == (255, 255, 255)
    assert result.getpixel((112, 112)) == (255, 0, 0)


def test_consistent_preprocessing():
    image = Image.new("RGB", (300, 500), "red")

    first = preprocess_image(image)
    second = preprocess_image(image)

    assert torch.equal(first, second)