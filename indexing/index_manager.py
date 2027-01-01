import argparse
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
    CLIP_EMBEDDINGS_PATH,
    CLIP_PRODUCT_MAPPING_PATH,
    CLIP_EMBEDDING_DIM,
    CLIP_FLAT_INDEX_PATH,
    CLIP_HNSW_INDEX_PATH,
    HNSW_M,
    HNSW_EF_CONSTRUCTION,
    HNSW_EF_SEARCH,
)


def load_embeddings(model_name="resnet50"):
    """Load normalized embeddings and product mapping."""

    # Select model-specific files and embedding dimension
    if model_name == "resnet50":
        embeddings_path = EMBEDDINGS_PATH
        mapping_path = PRODUCT_MAPPING_PATH
        embedding_dim = EMBEDDING_DIM

    elif model_name == "clip":
        embeddings_path = CLIP_EMBEDDINGS_PATH
        mapping_path = CLIP_PRODUCT_MAPPING_PATH
        embedding_dim = CLIP_EMBEDDING_DIM

    else:
        raise ValueError("Invalid model name.")

    embeddings = np.load(embeddings_path)

    with open(mapping_path, "r", encoding="utf-8") as file:
        product_mapping = json.load(file)

    if embeddings.ndim != 2 or embeddings.shape[1] != embedding_dim:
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

    # Determine embedding dimension from the input vectors
    embedding_dim = embeddings.shape[1]

    index = faiss.IndexFlatIP(embedding_dim)
    index.add(embeddings)

    return index


def build_hnsw_index(embeddings):
    """Build an approximate HNSW search index."""

    embedding_dim = embeddings.shape[1]

    index = faiss.IndexHNSWFlat(
        embedding_dim,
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


def load_index(path, embedding_dim=EMBEDDING_DIM):
    """Load an existing FAISS index."""

    index = faiss.read_index(str(path))

    if index.d != embedding_dim:
        raise ValueError("Invalid index dimensions.")

    if index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError("Invalid index similarity metric.")

    if isinstance(index, faiss.IndexHNSWFlat):
        index.hnsw.efSearch = HNSW_EF_SEARCH

    return index


def search_candidates(indexes, query, mode, candidate_k, eligible_ids=None):
    """Yield ranked candidates and the index that actually supplied them."""
    flat = indexes["flat"]
    if eligible_ids is not None:
        # HNSW can miss eligible vectors even when asked for the whole index.
        ids = np.asarray(eligible_ids, dtype=np.int64)
        if ids.size:
            params = faiss.SearchParameters(sel=faiss.IDSelectorArray(ids))
            scores, indices = flat.search(query, ids.size, params=params)
            yield "flat", zip(scores[0], indices[0])
        return

    if not flat.ntotal:
        return

    k = min(candidate_k, flat.ntotal)
    scores, indices = indexes[mode].search(query, k)
    yield mode, zip(scores[0], indices[0])

    # Only pay for a full exact search if the caller still needs results.
    if mode == "hnsw" or k < flat.ntotal:
        scores, indices = flat.search(query, flat.ntotal)
        yield "flat", zip(scores[0], indices[0])


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["resnet50", "clip"],
        default="resnet50",
    )

    args = parser.parse_args()

    # Select model-specific index output paths
    if args.model == "clip":
        flat_index_path = CLIP_FLAT_INDEX_PATH
        hnsw_index_path = CLIP_HNSW_INDEX_PATH
    else:
        flat_index_path = FLAT_INDEX_PATH
        hnsw_index_path = HNSW_INDEX_PATH

    embeddings, product_mapping = load_embeddings(args.model)

    print("Model:", args.model)
    print("Total embeddings:", len(embeddings))
    print("Embedding dimensions:", embeddings.shape[1])
    print("Product mappings:", len(product_mapping))

    # Build Flat index
    print("\nBuilding Flat index...", flush=True)

    start = time.perf_counter()

    flat_index = build_flat_index(embeddings)
    save_index(flat_index, flat_index_path)

    print("Flat indexed vectors:", flat_index.ntotal)
    print(f"Flat build and save time: {time.perf_counter() - start:.2f}s")
    print("Saved:", flat_index_path)

    del flat_index

    # Build HNSW index
    print("\nBuilding HNSW index...", flush=True)

    start = time.perf_counter()

    hnsw_index = build_hnsw_index(embeddings)
    save_index(hnsw_index, hnsw_index_path)

    print("HNSW indexed vectors:", hnsw_index.ntotal)
    print(f"HNSW build and save time: {time.perf_counter() - start:.2f}s")
    print("Saved:", hnsw_index_path)

    print("\nIndex construction completed successfully.")


if __name__ == "__main__":
    main()