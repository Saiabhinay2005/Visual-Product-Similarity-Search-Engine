import json

import numpy as np
import pandas as pd
from PIL import Image

from config import (
    METADATA_PATH,
    PRODUCT_MAPPING_PATH,
    FLAT_INDEX_PATH,
    HNSW_INDEX_PATH,
    EMBEDDING_DIM,
    TOP_K,
    MIN_SIMILARITY_SCORE,
)

from feature_extraction.feature_extractor import FeatureExtractor
from feature_extraction.normalize_embeddings import l2_normalize
from indexing.index_manager import load_index
from feature_extraction.embeddings import resolve_image_path
from retrieval.text_search import filter_products

# Extract color histogram from central region
def extract_color(image):

    image = image.convert("RGB")

    width, height = image.size

    image = image.crop((
        int(width * 0.30),
        int(height * 0.25),
        max(int(width * 0.30) + 1, int(width * 0.70)),
        max(int(height * 0.25) + 1, int(height * 0.65))
    ))

    image = image.resize((64, 64))

    histogram = np.array(
        image.histogram(), dtype=np.float32
    )

    return histogram / histogram.sum()


# Calculate color similarity
def compare_color(query_color, product_color):

    return float(
        np.minimum(query_color, product_color).sum()
    )


class SimilaritySearch:

    def __init__(self, image_dir=None):

        self.image_dir = image_dir

        # Load product metadata
        self.metadata = pd.read_csv(
            METADATA_PATH,
            dtype={"product_id": str}
        ).set_index("product_id")

        if not self.metadata.index.is_unique:
            raise ValueError("Duplicate product_id values found")

        # Load product mapping
        with open(PRODUCT_MAPPING_PATH, "r", encoding="utf-8") as file:
            self.product_mapping = json.load(file)

        # Validate product mapping
        if set(self.product_mapping) != {
            str(i) for i in range(len(self.product_mapping))
        }:
            raise ValueError("Invalid product mapping keys.")

        if len(set(self.product_mapping.values())) != len(self.product_mapping):
            raise ValueError("Duplicate product IDs.")

        if set(self.product_mapping.values()) != set(self.metadata.index):
            raise ValueError("Product mapping and metadata mismatch.")

        # Load existing FAISS indexes
        self.indexes = {
            "flat": load_index(FLAT_INDEX_PATH),
            "hnsw": load_index(HNSW_INDEX_PATH),
        }

        for index in self.indexes.values():
            if index.ntotal != len(self.product_mapping):
                raise ValueError("Index and product mapping mismatch.")

        # Load pretrained ResNet50 model
        self.extractor = FeatureExtractor()

    def extract_query_embedding(self, image: Image.Image):

        # Extract image features
        embedding = self.extractor.extract(image)

        # Convert to 2D float32 array
        embedding = np.asarray(
            embedding, dtype=np.float32
        ).reshape(1, -1)

        # Validate embedding
        if embedding.shape != (1, EMBEDDING_DIM):
            raise ValueError("Invalid embedding dimensions.")

        if not np.isfinite(embedding).all():
            raise ValueError("Invalid embedding values.")

        norm = np.linalg.norm(embedding)

        if not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError("Invalid embedding norm.")

        # Apply L2 normalization
        return l2_normalize(embedding)
    def search(self, image: Image.Image, top_k=TOP_K, mode="hnsw",
           category=None, color=None, gender=None):

        # Validate search parameters
        if mode not in self.indexes:
            raise ValueError("Invalid search mode.")

        if type(top_k) is not int or top_k <= 0:
            raise ValueError("Top-K must be a positive integer.")
        allowed_ids = None

        if category or color or gender:
            allowed_ids = set(
                filter_products(
                    self.metadata, category, color, gender
                ).index
            )

            if not allowed_ids:
                return []

        # Generate query embedding
        query = self.extract_query_embedding(image)

        # Select search index
        index = self.indexes[mode]

        top_k = min(top_k, index.ntotal)

        if top_k == 0:
            return []

        # Retrieve candidates for color reranking
        candidate_k = top_k
        query_color = None

        if self.image_dir is not None:
            candidate_k = min(max(20, top_k), index.ntotal)
            query_color = extract_color(image)
        # Search the full catalogue when metadata filters are selected
        if allowed_ids is not None:
            candidate_k = index.ntotal
        # Perform cosine similarity search
        scores, indices = index.search(query, candidate_k)

        results = []

        for score, vector_id in zip(scores[0], indices[0]):

            if vector_id == -1:
                continue

            similarity_score = float(np.clip(score, -1.0, 1.0))

            if similarity_score < MIN_SIMILARITY_SCORE:
                continue

            # Get actual product ID
            product_id = self.product_mapping[str(vector_id)]
            # Skip products that do not match selected filters
            if allowed_ids is not None and product_id not in allowed_ids:
                continue

            # Get product details
            product = self.metadata.loc[product_id]

            final_score = similarity_score

            # Apply color-based reranking
            if query_color is not None:

                image_path = resolve_image_path(
                    self.image_dir,
                    str(product["image_path"])
                )

                try:
                    with Image.open(image_path) as product_image:
                        product_color = extract_color(product_image)
                except OSError:
                    continue

                color_score = compare_color(
                    query_color, product_color
                )

                final_score = (
                    0.8 * similarity_score +
                    0.2 * color_score
                )

            results.append({
                "product_id": product_id,
                "product_name": str(product["product_name"]),
                "category": str(product["category"]),
                "image_path": str(product["image_path"]),
                "cosine_similarity": similarity_score,
                "similarity_score": final_score
            })

        # Sort products by combined similarity
        results.sort(
            key=lambda product: product["similarity_score"],
            reverse=True)
        unique_results = []
        seen_names = set()

        for product in results:
            name = product["product_name"].strip().lower()

            if name not in seen_names:
                unique_results.append(product)
                seen_names.add(name)
        return unique_results[:top_k]