import json
from functools import lru_cache

import numpy as np
import pandas as pd
from PIL import Image

from config import (
    METADATA_PATH,
    CLIP_PRODUCT_MAPPING_PATH,
    CLIP_FLAT_INDEX_PATH,
    CLIP_HNSW_INDEX_PATH,
    CLIP_EMBEDDING_DIM,
    TOP_K,
)

from feature_extraction.embeddings import resolve_image_path
from feature_extraction.feature_extractor import FeatureExtractor
from feature_extraction.normalize_embeddings import l2_normalize
from indexing.index_manager import load_index, search_candidates
from retrieval import photo_digest
from retrieval.text_search import filter_products


@lru_cache(maxsize=2048)
def _blank_photo(path, mtime_ns):
    # Cache only the check, never the decoded image.
    with Image.open(path) as photo:
        photo.draft("RGB", (96, 96))
        return photo.getcolors(1) is not None


class CLIPSearch:

    def __init__(self, image_dir=None):

        self.image_dir = image_dir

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

        if set(self.product_mapping.values()) != set(
            self.metadata.index
        ):
            raise ValueError("Product mapping and metadata mismatch.")

        self.vector_ids = {
            pid: int(i) for i, pid in self.product_mapping.items()
        }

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

    # Validate and normalize an embedding
    def normalize_embedding(self, embedding):

        embedding = np.asarray(
            embedding, dtype=np.float32
        ).reshape(1, -1)

        if embedding.shape != (1, CLIP_EMBEDDING_DIM):
            raise ValueError("Invalid embedding dimensions.")

        if not np.isfinite(embedding).all():
            raise ValueError("Invalid embedding values.")

        norm = np.linalg.norm(embedding)

        if not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError("Invalid embedding norm.")

        return l2_normalize(embedding)

    def extract_query_embedding(
        self,
        image=None,
        text="",
        return_components=False,
        image_features=None,
        text_features=None
    ):

        text = text.strip()

        if image is None and not text:
            raise ValueError("Provide an image or text query.")

        image_embedding = None
        text_embedding = None

        # Extract image features
        if image is not None:

            if image_features is None:
                image_features = self.extractor.extract(image)
            image_embedding = self.normalize_embedding(image_features)

        # Extract text features
        if text:

            if text_features is None:
                text_features = self.extractor.extract_text(text)
            text_embedding = self.normalize_embedding(text_features)

        # Select or combine embeddings
        if image_embedding is not None and text_embedding is not None:

            embedding = (
                0.5 * image_embedding
                + 0.5 * text_embedding
            )

        elif image_embedding is not None:
            embedding = image_embedding

        else:
            embedding = text_embedding

        # Normalize the final query embedding
        embedding = self.normalize_embedding(embedding)

        # Return individual embeddings for explainability
        if return_components:

            return (
                embedding,
                image_embedding,
                text_embedding
            )

        return embedding

    def search(
        self,
        image=None,
        text="",
        top_k=TOP_K,
        mode="hnsw",
        category=None,
        color=None,
        gender=None,
        image_features=None,
        text_features=None
    ):

        # Validate search parameters
        if mode not in self.indexes:
            raise ValueError("Invalid search mode.")

        if type(top_k) is not int or top_k <= 0:
            raise ValueError("Top-K must be a positive integer.")

        if image is None and not text.strip():
            raise ValueError("Provide an image or text query.")

        # Apply metadata filters
        eligible_ids = None

        if category or color or gender:
            products = filter_products(self.metadata, category, color, gender)
            if products.empty:
                return []
            eligible_ids = [self.vector_ids[pid] for pid in products.index]

        # A uniform image has no product detail. Keep a valid text query.
        if image is not None and image.getcolors(1) is not None:
            if not text.strip():
                return []
            image = None

        # Generate query embeddings only once
        query, image_embedding, text_embedding = (
            self.extract_query_embedding(
                image,
                text,
                return_components=True,
                image_features=image_features,
                text_features=text_features
            )
        )

        results = []
        for retrieval_mode, candidates in search_candidates(
            self.indexes, query, mode, max(20, top_k), eligible_ids
        ):
            results = []
            seen_names = set()
            seen_photos = set()

            for score, vector_id in candidates:
                if vector_id == -1:
                    continue

                product_id = self.product_mapping[
                    str(vector_id)
                ]

                product = self.metadata.loc[product_id]

                # Cosine is the final CLIP score, so the first match wins.
                name = str(
                    product["product_name"]
                ).strip().lower()

                if name in seen_names:
                    continue

                # A blank catalogue photo can outrank a real small product.
                if self.image_dir is not None:
                    path = resolve_image_path(
                        self.image_dir, str(product["image_path"])
                    )
                    try:
                        mtime = path.stat().st_mtime_ns
                        if text_embedding is None and _blank_photo(path, mtime):
                            continue
                        digest = photo_digest(path, mtime)
                    except OSError:
                        continue
                    if digest in seen_photos:
                        continue
                    seen_photos.add(digest)

                seen_names.add(name)

                similarity = float(
                    np.clip(score, -1.0, 1.0)
                )

                image_similarity = None
                text_similarity = None

                # Calculate component scores for combined search
                if (
                    image_embedding is not None
                    and text_embedding is not None
                ):

                    product_embedding = (
                        self.indexes["flat"].reconstruct(
                            int(vector_id)
                        )
                    )

                    image_similarity = float(
                        np.clip(
                            image_embedding[0] @ product_embedding,
                            -1.0, 1.0
                        )
                    )

                    text_similarity = float(
                        np.clip(
                            text_embedding[0] @ product_embedding,
                            -1.0, 1.0
                        )
                    )

                # Image-only search
                elif image_embedding is not None:

                    image_similarity = similarity

                # Text-only search
                else:

                    text_similarity = similarity

                # Store retrieval and explainability details
                results.append({
                    "product_id": product_id,
                    "product_name": str(product["product_name"]),
                    "category": str(product["category"]),
                    "image_path": str(product["image_path"]),
                    "image_similarity": image_similarity,
                    "text_similarity": text_similarity,
                    "cosine_similarity": similarity,
                    "similarity_score": similarity,
                    "retrieval_mode": retrieval_mode
                })

                # Return when enough unique products are found
                if len(results) == top_k:
                    return results

        # Return available results if fewer than Top-K exist
        return results
