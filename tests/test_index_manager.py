import faiss
import numpy as np

from config import (
    EMBEDDING_DIM,
    HNSW_EF_CONSTRUCTION,
    HNSW_EF_SEARCH,
    HNSW_M,
)

from index_manager import (
    build_flat_index,
    build_hnsw_index,
    save_index,
    load_index,
)


def sample_embeddings():
    rng = np.random.default_rng(42)

    embeddings = rng.random(
        (100, EMBEDDING_DIM)
    ).astype(np.float32)

    embeddings /= np.linalg.norm(
        embeddings, axis=1, keepdims=True
    )

    return embeddings


def test_flat_index():
    embeddings = sample_embeddings()
    index = build_flat_index(embeddings)

    assert index.ntotal == 100
    assert index.d == EMBEDDING_DIM
    assert index.metric_type == faiss.METRIC_INNER_PRODUCT


def test_hnsw_index():
    embeddings = sample_embeddings()
    index = build_hnsw_index(embeddings)

    assert index.ntotal == 100
    assert index.d == EMBEDDING_DIM
    assert index.metric_type == faiss.METRIC_INNER_PRODUCT

    assert index.hnsw.nb_neighbors(1) == HNSW_M
    assert index.hnsw.efConstruction == HNSW_EF_CONSTRUCTION
    assert index.hnsw.efSearch == HNSW_EF_SEARCH


def test_flat_search():
    embeddings = sample_embeddings()
    index = build_flat_index(embeddings)

    scores, ids = index.search(embeddings[:1], 5)

    assert ids[0][0] == 0
    assert np.isclose(scores[0][0], 1.0)
    assert ids.shape == (1, 5)


def test_hnsw_search():
    embeddings = sample_embeddings()
    index = build_hnsw_index(embeddings)

    scores, ids = index.search(embeddings[:1], 5)

    assert ids[0][0] == 0
    assert np.isclose(scores[0][0], 1.0)
    assert ids.shape == (1, 5)


def test_save_and_load_flat(tmp_path):
    embeddings = sample_embeddings()
    index = build_flat_index(embeddings)

    path = tmp_path / "flat.faiss"

    save_index(index, path)
    loaded_index = load_index(path)

    assert path.exists()
    assert loaded_index.ntotal == 100
    assert loaded_index.d == EMBEDDING_DIM


def test_save_and_load_hnsw(tmp_path):
    embeddings = sample_embeddings()
    index = build_hnsw_index(embeddings)

    path = tmp_path / "hnsw.faiss"

    save_index(index, path)
    loaded_index = load_index(path)

    assert path.exists()
    assert loaded_index.ntotal == 100
    assert loaded_index.d == EMBEDDING_DIM
    assert loaded_index.hnsw.efSearch == HNSW_EF_SEARCH