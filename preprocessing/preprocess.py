from PIL import Image, ImageOps
from torchvision import transforms

from config import IMAGE_SIZE


# ImageNet normalization values
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]


def prepare_image(image: Image.Image) -> Image.Image:
    """Convert an image into a 224 x 224 RGB image."""

    # 1. Correct image orientation
    image = ImageOps.exif_transpose(image)

    # 2. Handle transparency and convert to RGB
    if image.mode in ("RGBA", "LA", "P") or "transparency" in image.info:
        image = image.convert("RGBA")

        background = Image.new(
            "RGB", image.size, (255, 255, 255)
        )

        background.paste(
            image, mask=image.getchannel("A")
        )

        image = background

    else:
        image = image.convert("RGB")

    
    
    # 3. Resize while preserving aspect ratio
    width, height = image.size
    scale = IMAGE_SIZE / max(width, height)

    image = image.resize(
    (
        max(1, round(width * scale)),
        max(1, round(height * scale))
    ),
    Image.Resampling.BICUBIC
)

    # 4. Add white padding to make a square image
    canvas = Image.new(
        "RGB",
        (IMAGE_SIZE, IMAGE_SIZE),
        (255, 255, 255)
    )

    width, height = image.size

    canvas.paste(
        image,
        (
            (IMAGE_SIZE - width) // 2,
            (IMAGE_SIZE - height) // 2
        )
    )

    return canvas


# 5. Tensor conversion and ImageNet normalization
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=IMAGE_MEAN,
        std=IMAGE_STD
    )
])


def preprocess_image(image: Image.Image):
    """Return a normalized tensor ready for ResNet50."""

    image = prepare_image(image)

    return transform(image)