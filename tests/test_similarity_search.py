import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import similarity_search as ss

from config import EMBEDDING_DIM

from index_manager import (
    build_flat_index,
    build_hnsw_index,
    save_index,
)

from evaluation import (
    precision_at_k,
    recall_at_k,
    hnsw_recall_at_k,
)


class DummyExtractor:

    def extract(self, image):

        embedding = np.zeros(
            EMBEDDING_DIM, dtype=np.float32
        )

        embedding[0] = 2.0

        return embedding


@pytest.fixture
def search_engine(tmp_path, monkeypatch):

    # Create sample normalized embeddings
    embeddings = np.eye(
        10, EMBEDDING_DIM, dtype=np.float32
    )

    # Create sample metadata
    metadata = pd.DataFrame({
        "product_id": [str(i) for i in range(10)],
        "product_name": [f"Product {i}" for i in range(10)],
        "category": ["Shoes"] * 10,
        "image_path": [f"{i}.jpg" for i in range(10)],
    })

    mapping = {
        str(i): str(i) for i in range(10)
    }

    metadata_path = tmp_path / "metadata.csv"
    mapping_path = tmp_path / "product_mapping.json"

    flat_path = tmp_path / "flat.faiss"
    hnsw_path = tmp_path / "hnsw.faiss"

    metadata.to_csv(metadata_path, index=False)

    with open(mapping_path, "w", encoding="utf-8") as file:
        json.dump(mapping, file)

    # Build temporary test indexes
    save_index(build_flat_index(embeddings), flat_path)
    save_index(build_hnsw_index(embeddings), hnsw_path)

    # Use temporary files instead of actual project files
    monkeypatch.setattr(ss, "METADATA_PATH", metadata_path)
    monkeypatch.setattr(ss, "PRODUCT_MAPPING_PATH", mapping_path)
    monkeypatch.setattr(ss, "FLAT_INDEX_PATH", flat_path)
    monkeypatch.setattr(ss, "HNSW_INDEX_PATH", hnsw_path)

    # Avoid loading the actual ResNet50 model
    monkeypatch.setattr(ss, "FeatureExtractor", DummyExtractor)

    return ss.SimilaritySearch()


def test_query_embedding(search_engine):

    image = Image.new("RGB", (224, 224))

    embedding = search_engine.extract_query_embedding(image)

    assert embedding.shape == (1, EMBEDDING_DIM)
    assert embedding.dtype == np.float32
    assert np.isclose(np.linalg.norm(embedding), 1.0)


@pytest.mark.parametrize("mode", ["flat", "hnsw"])
def test_similarity_search(search_engine, mode):

    image = Image.new("RGB", (224, 224))

    results = search_engine.search(image, mode=mode)

    assert len(results) == 5
    assert results[0]["product_id"] == "0"
    assert np.isclose(results[0]["similarity_score"], 1.0)


def test_product_mapping(search_engine):

    image = Image.new("RGB", (224, 224))

    results = search_engine.search(image)

    assert results[0]["product_name"] == "Product 0"
    assert results[0]["category"] == "Shoes"
    assert results[0]["image_path"] == "0.jpg"


def test_invalid_mode(search_engine):

    image = Image.new("RGB", (224, 224))

    with pytest.raises(ValueError):
        search_engine.search(image, mode="invalid")


@pytest.mark.parametrize("top_k", [0, -1, 2.5, True])
def test_invalid_top_k(search_engine, top_k):

    image = Image.new("RGB", (224, 224))

    with pytest.raises(ValueError):
        search_engine.search(image, top_k=top_k)


def test_invalid_embedding(search_engine, monkeypatch):

    monkeypatch.setattr(
        search_engine.extractor,
        "extract",
        lambda image: np.zeros(EMBEDDING_DIM, dtype=np.float32)
    )

    image = Image.new("RGB", (224, 224))

    with pytest.raises(ValueError):
        search_engine.search(image)


def test_precision():

    assert precision_at_k(4, 5) == 0.8


def test_recall():

    assert recall_at_k(4, 20) == 0.2


def test_hnsw_recall():

    flat_ids = [1, 2, 3, 4, 5]
    hnsw_ids = [1, 2, 3, 4, 6]

    assert hnsw_recall_at_k(flat_ids, hnsw_ids) == 0.8