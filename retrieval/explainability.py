import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image

from config import EMBEDDING_DIM
from preprocessing.preprocess import prepare_image, transform


def generate_gradcam(extractor, image, product_embedding):
    """Highlight image regions contributing to product similarity."""

    if extractor.model_name != "resnet50":
        raise ValueError("Grad-CAM requires ResNet50.")

    model = extractor.model
    device = extractor.device

    with torch.inference_mode(False), torch.enable_grad():

        # Prepare the query image
        prepared_image = prepare_image(image)

        input_tensor = transform(
            prepared_image
        ).unsqueeze(0).to(device)

        # Load the retrieved product embedding
        target = torch.tensor(
            product_embedding,
            dtype=torch.float32,
            device=device
        ).reshape(1, -1)

        # Validate the product embedding
        if target.shape != (1, EMBEDDING_DIM):
            raise ValueError("Invalid product embedding dimensions.")

        if not torch.isfinite(target).all():
            raise ValueError("Invalid product embedding.")

        if torch.linalg.vector_norm(target).item() <= 1e-12:
            raise ValueError("Invalid product embedding norm.")

        # Extract spatial features from ResNet50
        with torch.no_grad():

            features = model.conv1(input_tensor)
            features = model.bn1(features)
            features = model.relu(features)
            features = model.maxpool(features)

            features = model.layer1(features)
            features = model.layer2(features)
            features = model.layer3(features)
            features = model.layer4(features)

        # Enable gradients for the final convolutional features
        features = features.detach().requires_grad_(True)

        # Generate the query embedding
        embedding = model.avgpool(features)
        embedding = torch.flatten(embedding, 1)
        embedding = model.fc(embedding)

        # Calculate cosine similarity with the retrieved product
        similarity = F.cosine_similarity(
            embedding, target, dim=1
        )

        # Calculate gradients of the similarity score
        gradients = torch.autograd.grad(
            similarity.sum(), features
        )[0]

        # Calculate the importance of each feature channel
        weights = gradients.mean(
            dim=(2, 3), keepdim=True
        )

        # Generate the Grad-CAM heatmap
        heatmap = (weights * features).sum(dim=1)

        # Keep regions contributing positively to similarity
        heatmap = torch.relu(heatmap)

        maximum = heatmap.max().item()

        if not np.isfinite(maximum) or maximum <= 1e-12:
            return None

        # Normalize heatmap values between 0 and 1
        heatmap = heatmap / maximum

        heatmap = heatmap.squeeze().detach().cpu().numpy()

    # Convert heatmap into an image mask
    mask = Image.fromarray(
        (heatmap * 160).astype(np.uint8)
    )

    mask = mask.resize(
        prepared_image.size,
        Image.Resampling.BILINEAR
    )

    # Create red highlighting
    overlay = Image.new(
        "RGB", prepared_image.size, (255, 0, 0)
    )

    # Overlay the heatmap on the query image
    explained_image = Image.composite(
        overlay, prepared_image, mask
    )

    return explained_image