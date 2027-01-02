import json
from functools import lru_cache

import numpy as np
import pandas as pd

from PIL import Image, ImageCms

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
from indexing.index_manager import load_index, search_candidates
from feature_extraction.embeddings import resolve_image_path
from retrieval import photo_digest
from retrieval.text_search import filter_products


_TO_LAB = ImageCms.buildTransform(
    ImageCms.createProfile("sRGB"), ImageCms.createProfile("LAB"), "RGB", "LAB"
)


def extract_color(image):
    """Estimate the main foreground color in CIELAB."""
    small = image.convert("RGB").resize((48, 48)).crop((8, 8, 40, 40))
    pixels = np.asarray(_TO_LAB.apply(small))
    # Pillow stores L* on 0..255 and a*, b* as signed bytes.
    lab = pixels.astype(np.float32)
    lab[..., 0] *= 100 / 255
    lab[..., 1:] = pixels[..., 1:].view(np.int8)

    # Ignore near-white studio backgrounds, retaining all-white products.
    foreground = lab[np.asarray(small).min(axis=2) < 245]
    return np.median(foreground if len(foreground) else lab.reshape(-1, 3), axis=0)


def compare_color(query_color, product_color):
    # Scale CIE76 distance by the black-to-white lightness range.
    distance = float(np.linalg.norm(query_color - product_color))
    return max(0.0, 1.0 - distance / 100)


@lru_cache(maxsize=2048)
def _catalog_color(path, mtime_ns):
    # The modification time invalidates the descriptor when a photo changes.
    with Image.open(path) as photo:
        photo.draft("RGB", (96, 96))
        return extract_color(photo)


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
        with open(
            PRODUCT_MAPPING_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            self.product_mapping = json.load(file)

        # Validate product mapping
        if set(self.product_mapping) != {
            str(i) for i in range(len(self.product_mapping))
        }:

            raise ValueError("Invalid product mapping keys.")

        if len(set(self.product_mapping.values())) != len(
            self.product_mapping
        ):

            raise ValueError("Duplicate product IDs.")

        if set(self.product_mapping.values()) != set(
            self.metadata.index
        ):

            raise ValueError("Product mapping and metadata mismatch.")

        self.vector_ids = {
            pid: int(i) for i, pid in self.product_mapping.items()
        }

        # Load existing FAISS indexes
        self.indexes = {
            "flat": load_index(FLAT_INDEX_PATH),
            "hnsw": load_index(HNSW_INDEX_PATH),
        }

        for index in self.indexes.values():

            if index.ntotal != len(self.product_mapping):

                raise ValueError(
                    "Index and product mapping mismatch."
                )

        # Load pretrained ResNet50 model
        self.extractor = FeatureExtractor()

    def extract_query_embedding(self, image: Image.Image, image_features=None):

        # Extract image features
        embedding = image_features
        if embedding is None:
            embedding = self.extractor.extract(image)

        # Convert to 2D float32 array
        embedding = np.asarray(
            embedding,
            dtype=np.float32
        ).reshape(1, -1)

        # Validate embedding dimensions
        if embedding.shape != (1, EMBEDDING_DIM):

            raise ValueError("Invalid embedding dimensions.")

        if not np.isfinite(embedding).all():

            raise ValueError("Invalid embedding values.")

        norm = np.linalg.norm(embedding)

        if not np.isfinite(norm) or norm <= 1e-12:

            raise ValueError("Invalid embedding norm.")

        # Apply L2 normalization
        return l2_normalize(embedding)

    def _unique_results(self, scored, top_k):
        # Only accepted results reserve a name or photo, in final score order.
        results = []
        names, photos = set(), set()
        for product in sorted(scored, key=lambda p: p["similarity_score"], reverse=True):
            name = product["product_name"].strip().lower()
            if name in names:
                continue
            if self.image_dir is not None:
                path = resolve_image_path(self.image_dir, product["image_path"])
                try:
                    digest = photo_digest(path, path.stat().st_mtime_ns)
                except OSError:
                    continue
                if digest in photos:
                    continue
                photos.add(digest)
            names.add(name)
            results.append(product)
            if len(results) == top_k:
                break
        return results

    def search(
        self,
        image: Image.Image,
        top_k=TOP_K,
        mode="hnsw",
        category=None,
        color=None,
        gender=None,
        image_features=None
    ):

        # Validate search parameters
        if mode not in self.indexes:

            raise ValueError("Invalid search mode.")

        if type(top_k) is not int or top_k <= 0:

            raise ValueError("Top-K must be a positive integer.")

        # Apply selected metadata filters
        eligible_ids = None

        if category or color or gender:
            products = filter_products(self.metadata, category, color, gender)
            if products.empty:
                return []
            eligible_ids = [self.vector_ids[pid] for pid in products.index]

        # Generate query embedding only once
        query = self.extract_query_embedding(image, image_features)

        query_color = None
        candidate_limit = top_k
        if self.image_dir is not None:
            query_color = extract_color(image)
            candidate_limit = max(25, top_k * 5)

        results = []
        for retrieval_mode, candidates in search_candidates(
            self.indexes, query, mode, max(20, candidate_limit), eligible_ids
        ):
            scored = []
            next_check = candidate_limit
            for rank, (score, vector_id) in enumerate(candidates):
                if rank >= next_check:
                    results = self._unique_results(scored, top_k)
                    if len(results) == top_k:
                        return results
                    next_check += top_k - len(results)
                if vector_id == -1:
                    continue

                similarity_score = float(
                    np.clip(score, -1.0, 1.0)
                )

                # Candidates are in descending cosine order.
                if similarity_score < MIN_SIMILARITY_SCORE:
                    break

                # Get actual product ID
                product_id = self.product_mapping[
                    str(vector_id)
                ]

                product = self.metadata.loc[product_id]
                final_score = similarity_score
                color_score = None

                # Apply color-based reranking
                if query_color is not None:

                    image_path = resolve_image_path(
                        self.image_dir,
                        str(product["image_path"])
                    )

                    try:

                        product_color = _catalog_color(
                            image_path, image_path.stat().st_mtime_ns
                        )

                    except OSError:
                        continue

                    color_score = compare_color(
                        query_color,
                        product_color
                    )

                    # Combine visual and color similarity
                    final_score = (
                        0.8 * similarity_score
                        + 0.2 * color_score
                    )

                scored.append({
                    "product_id": product_id,
                    "product_name": str(product["product_name"]),
                    "category": str(product["category"]),
                    "image_path": str(product["image_path"]),
                    "cosine_similarity": similarity_score,
                    "color_similarity": color_score,
                    "similarity_score": final_score,
                    "retrieval_mode": retrieval_mode
                })

            results = self._unique_results(scored, top_k)
            if len(results) == top_k:
                return results

        # Return available results if fewer than Top-K qualify
        return results
