import json
import time

import faiss
import numpy as np

from config import (
    EMBEDDINGS_PATH,
    PRODUCT_MAPPING_PATH,
    EMBEDDING_DIM,
    FLAT_INDEX_PATH,
    HNSW_INDEX_PATH,
    HNSW_M,
    HNSW_EF_CONSTRUCTION,
    HNSW_EF_SEARCH,
)


def load_embeddings():
    """Load normalized embeddings and product mapping."""

    embeddings = np.load(EMBEDDINGS_PATH)

    with open(PRODUCT_MAPPING_PATH, "r", encoding="utf-8") as file:
        product_mapping = json.load(file)

    if embeddings.ndim != 2 or embeddings.shape[1] != EMBEDDING_DIM:
        raise ValueError("Invalid embedding dimensions.")

    if embeddings.dtype != np.float32:
        raise ValueError("Embeddings must have float32 data type.")

    if len(embeddings) != len(product_mapping):
        raise ValueError("Embeddings and product mapping count mismatch.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinite values.")

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-5, rtol=0):
        raise ValueError("Embeddings are not L2-normalized.")

    if set(product_mapping) != {str(i) for i in range(len(embeddings))}:
        raise ValueError("Invalid product mapping keys.")

    return embeddings, product_mapping


def build_flat_index(embeddings):
    """Build an exact inner product search index."""

    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(embeddings)

    return index


def build_hnsw_index(embeddings):
    """Build an approximate HNSW search index."""

    index = faiss.IndexHNSWFlat(
        EMBEDDING_DIM,
        HNSW_M,
        faiss.METRIC_INNER_PRODUCT,
    )

    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    index.hnsw.efSearch = HNSW_EF_SEARCH

    index.add(embeddings)

    return index


def save_index(index, path):
    """Save a FAISS index to disk."""

    faiss.write_index(index, str(path))


def load_index(path):
    """Load an existing FAISS index."""

    index = faiss.read_index(str(path))

    if index.d != EMBEDDING_DIM:
        raise ValueError("Invalid index dimensions.")

    if index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError("Invalid index similarity metric.")

    if isinstance(index, faiss.IndexHNSWFlat):
        index.hnsw.efSearch = HNSW_EF_SEARCH

    return index


def main():

    embeddings, product_mapping = load_embeddings()

    print("Total embeddings:", len(embeddings))
    print("Embedding dimensions:", embeddings.shape[1])
    print("Product mappings:", len(product_mapping))

    # Build Flat index
    print("\nBuilding Flat index...", flush=True)

    start = time.perf_counter()

    flat_index = build_flat_index(embeddings)
    save_index(flat_index, FLAT_INDEX_PATH)

    print("Flat indexed vectors:", flat_index.ntotal)
    print(f"Flat build and save time: {time.perf_counter() - start:.2f}s")
    print("Saved:", FLAT_INDEX_PATH)

    del flat_index

    # Build HNSW index
    print("\nBuilding HNSW index...", flush=True)

    start = time.perf_counter()

    hnsw_index = build_hnsw_index(embeddings)
    save_index(hnsw_index, HNSW_INDEX_PATH)

    print("HNSW indexed vectors:", hnsw_index.ntotal)
    print(f"HNSW build and save time: {time.perf_counter() - start:.2f}s")
    print("Saved:", HNSW_INDEX_PATH)

    print("\nIndex construction completed successfully.")


if __name__ == "__main__":
    main()