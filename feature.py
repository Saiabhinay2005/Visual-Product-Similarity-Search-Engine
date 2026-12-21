
import torch
import numpy as np
import torch.nn.functional as F

from torchvision import models


class FeatureExtractor:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        weights = models.ResNet50_Weights.DEFAULT

        self.model = models.resnet50(
            weights=weights
        )

        self.model.fc = torch.nn.Identity()

        self.model = self.model.to(self.device)

        self.model.eval()

        self.transform = weights.transforms()

        print("ResNet50 loaded successfully")
        print("Device:", self.device)

    def extract(self, image):

        image = image.convert("RGB")

        tensor = self.transform(image)

        tensor = tensor.unsqueeze(0).to(self.device)

        with torch.inference_mode():

            features = self.model(tensor)

            features = F.normalize(
                features.float(),
                p=2,
                dim=1
            )

        return np.ascontiguousarray(
            features.cpu().numpy(),
            dtype=np.float32
        )
