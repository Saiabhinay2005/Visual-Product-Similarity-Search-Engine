import numpy as np
import torch

from PIL import Image
from torchvision import models
from transformers import CLIPModel, CLIPProcessor

from preprocessing.preprocess import preprocess_image


class FeatureExtractor:

    def __init__(self, model_name="resnet50"):

        self.model_name = model_name

        # Select CPU or GPU
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Load the selected pretrained model
        if model_name == "resnet50":
            self.model = models.resnet50(
                weights=models.ResNet50_Weights.IMAGENET1K_V2
            )
            self.model.fc = torch.nn.Identity()

        elif model_name == "clip":
            self.model = CLIPModel.from_pretrained(
                "openai/clip-vit-base-patch32"
            )
            self.processor = CLIPProcessor.from_pretrained(
                "openai/clip-vit-base-patch32"
            )

        else:
            raise ValueError("Invalid model name.")

        self.model.eval()
        self.model.to(self.device)

    @torch.inference_mode()
    def extract_batch(self, images: list[Image.Image]) -> np.ndarray:

        # Apply model-specific preprocessing and feature extraction
        if self.model_name == "clip":
            inputs = self.processor(
                images=images, return_tensors="pt"
            ).to(self.device)

            features = self.model.get_image_features(**inputs)

            if not isinstance(features, torch.Tensor):
                features = features.pooler_output

        else:
            batch = torch.stack([
                preprocess_image(image) for image in images
            ]).to(self.device)

            features = self.model(batch)

        return features.cpu().numpy().astype(np.float32)

    def extract(self, image: Image.Image) -> np.ndarray:

        return self.extract_batch([image])[0]

    def extract_text(self, text: str) -> np.ndarray:
        return self.extract_text_batch([text])[0]

    @torch.inference_mode()
    def extract_text_batch(self, texts: list[str]) -> np.ndarray:

        if self.model_name != "clip":
            raise ValueError("Text extraction requires CLIP.")

        if not texts or any(not text.strip() for text in texts):
            raise ValueError("Enter a text query.")

        # Tokenize text and generate its embedding
        inputs = self.processor(
            text=texts,
            padding=True,
            return_tensors="pt",
            truncation=True
        ).to(self.device)

        features = self.model.get_text_features(**inputs)

        if not isinstance(features, torch.Tensor):
            features = features.pooler_output

        return features.cpu().numpy().astype(np.float32)
