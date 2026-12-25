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

from feature_extractor import FeatureExtractor
from normalize_embeddings import l2_normalize
from index_manager import load_index


class SimilaritySearch:

    def __init__(self):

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

    def search(self, image: Image.Image, top_k=TOP_K, mode="hnsw"):

        # Validate search parameters
        if mode not in self.indexes:
            raise ValueError("Invalid search mode.")

        if type(top_k) is not int or top_k <= 0:
            raise ValueError("Top-K must be a positive integer.")

        # Generate query embedding
        query = self.extract_query_embedding(image)

        # Select search index
        index = self.indexes[mode]

        top_k = min(top_k, index.ntotal)

        if top_k == 0:
            return []

        # Perform cosine similarity search
        scores, indices = index.search(query, top_k)

        results = []

        for score, vector_id in zip(scores[0], indices[0]):

            if vector_id == -1:
                continue
            similarity_score = float(np.clip(score, -1.0, 1.0))

            if similarity_score < MIN_SIMILARITY_SCORE:
                continue

            # Get actual product ID
            product_id = self.product_mapping[str(vector_id)]

            # Get product details
            product = self.metadata.loc[product_id]

            results.append({
                "product_id": product_id,
                "product_name": str(product["product_name"]),
                "category": str(product["category"]),
                "image_path": str(product["image_path"]),
                "similarity_score":  similarity_score
            })

        return results