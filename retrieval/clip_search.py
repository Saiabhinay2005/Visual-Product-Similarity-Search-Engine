import json

import numpy as np
import pandas as pd

from config import (
    METADATA_PATH,
    CLIP_PRODUCT_MAPPING_PATH,
    CLIP_FLAT_INDEX_PATH,
    CLIP_HNSW_INDEX_PATH,
    CLIP_EMBEDDING_DIM,
    TOP_K,
)

from feature_extraction.feature_extractor import FeatureExtractor
from feature_extraction.normalize_embeddings import l2_normalize
from indexing.index_manager import load_index
from retrieval.text_search import filter_products


class CLIPSearch:

    def __init__(self):

        # Load product metadata
        self.metadata = pd.read_csv(
            METADATA_PATH,
            dtype={"product_id": str}
        ).set_index("product_id")

        # Load CLIP product mapping
        with open(
            CLIP_PRODUCT_MAPPING_PATH,
            "r",
            encoding="utf-8"
        ) as file:
            self.product_mapping = json.load(file)

        # Validate metadata and product mapping
        if not self.metadata.index.is_unique:
            raise ValueError("Duplicate product IDs in metadata.")

        if set(self.product_mapping) != {
            str(i) for i in range(len(self.product_mapping))
        }:
            raise ValueError("Invalid product mapping keys.")

        if len(self.product_mapping) != len(self.metadata):
            raise ValueError("Product mapping count mismatch.")

        if set(self.product_mapping.values()) != set(self.metadata.index):
            raise ValueError("Product mapping and metadata mismatch.")

        # Load CLIP FAISS indexes
        self.indexes = {
            "flat": load_index(
                CLIP_FLAT_INDEX_PATH, CLIP_EMBEDDING_DIM
            ),
            "hnsw": load_index(
                CLIP_HNSW_INDEX_PATH, CLIP_EMBEDDING_DIM
            ),
        }

        for index in self.indexes.values():
            if index.ntotal != len(self.product_mapping):
                raise ValueError("Index and product mapping mismatch.")

        # Load pretrained CLIP model
        self.extractor = FeatureExtractor("clip")

    def extract_query_embedding(self, image=None, text=""):

        text = text.strip()

        if image is None and not text:
            raise ValueError("Provide an image or text query.")

        # Extract image features
        if image is not None:
            image_embedding = self.extractor.extract(image)

            image_embedding = l2_normalize(
                image_embedding.reshape(1, -1)
            )

        # Extract text features
        if text:
            text_embedding = self.extractor.extract_text(text)

            text_embedding = l2_normalize(
                text_embedding.reshape(1, -1)
            )

        # Select or combine embeddings
        if image is not None and text:
            embedding = (
                0.5 * image_embedding +
                0.5 * text_embedding
            )

        elif image is not None:
            embedding = image_embedding

        else:
            embedding = text_embedding

        embedding = np.asarray(embedding, dtype=np.float32)

        # Validate query embedding
        if embedding.shape != (1, CLIP_EMBEDDING_DIM):
            raise ValueError("Invalid embedding dimensions.")

        if not np.isfinite(embedding).all():
            raise ValueError("Invalid embedding values.")

        if np.linalg.norm(embedding) <= 1e-12:
            raise ValueError("Invalid embedding norm.")

        return l2_normalize(embedding)

    def search(
        self,
        image=None,
        text="",
        top_k=TOP_K,
        mode="hnsw",
        category=None,
        color=None,
        gender=None
    ):

        # Validate search parameters
        if mode not in self.indexes:
            raise ValueError("Invalid search mode.")

        if type(top_k) is not int or top_k <= 0:
            raise ValueError("Top-K must be a positive integer.")

        if image is None and not text.strip():
            raise ValueError("Provide an image or text query.")

        # Apply metadata filters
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
        query = self.extract_query_embedding(image, text)

        # Select FAISS index
        index = self.indexes[mode]

        candidate_k = min(max(20, top_k), index.ntotal)

        if allowed_ids is not None:
            candidate_k = index.ntotal

        if candidate_k == 0:
            return []

        # Perform cosine similarity search
        scores, indices = index.search(query, candidate_k)

        results = []
        seen_names = set()

        for score, vector_id in zip(scores[0], indices[0]):

            if vector_id == -1:
                continue

            product_id = self.product_mapping[str(vector_id)]

            # Skip products that do not match filters
            if allowed_ids is not None and product_id not in allowed_ids:
                continue

            product = self.metadata.loc[product_id]

            # Remove duplicate product names
            name = str(product["product_name"]).strip().lower()

            if name in seen_names:
                continue

            seen_names.add(name)

            similarity = float(np.clip(score, -1.0, 1.0))

            results.append({
                "product_id": product_id,
                "product_name": str(product["product_name"]),
                "category": str(product["category"]),
                "image_path": str(product["image_path"]),
                "cosine_similarity": similarity,
                "similarity_score": similarity
            })

            # Stop after retrieving Top-K products
            if len(results) == top_k:
                break

        return results