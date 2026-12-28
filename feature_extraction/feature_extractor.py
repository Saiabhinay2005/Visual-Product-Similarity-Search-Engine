import numpy as np
import torch

from PIL import Image
from torchvision import models

from preprocessing.preprocess import preprocess_image


class FeatureExtractor:

    def __init__(self):

        # 1. Select CPU or GPU
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # 2. Load pretrained ResNet50
        self.model = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V2
        )

        # 3. Remove classification layer
        self.model.fc = torch.nn.Identity()

        # 4. Set evaluation mode and move model to device
        self.model.eval()
        self.model.to(self.device)

    @torch.inference_mode()
    def extract_batch(self, images: list[Image.Image]) -> np.ndarray:
        """Extract 2048-dimensional features from multiple images."""

        # 5. Preprocess and stack images
        batch = torch.stack([
            preprocess_image(image) for image in images
        ])

        batch = batch.to(self.device)

        # 6. Extract features
        features = self.model(batch)

        # 7. Convert features into NumPy array
        return features.cpu().numpy().astype(np.float32)

    def extract(self, image: Image.Image) -> np.ndarray:
        """Extract 2048-dimensional features from a single image."""

        return self.extract_batch([image])[0]