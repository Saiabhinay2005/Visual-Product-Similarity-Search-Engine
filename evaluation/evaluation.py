import json
import time
from collections import Counter

import numpy as np
import pandas as pd

from config import (
    METADATA_PATH,
    GALLERY_IDS_PATH,
    TEST_IDS_PATH,
    TOP_K,
)

from indexing.index_manager import (
    load_embeddings,
    build_flat_index,
    build_hnsw_index,
)


def precision_at_k(relevant_count, k):
    return relevant_count / k


def recall_at_k(relevant_count, total_relevant):
    if total_relevant == 0:
        return 0.0

    return relevant_count / total_relevant


def hnsw_recall_at_k(flat_ids, hnsw_ids):
    if not flat_ids:
        return 0.0

    return len(set(flat_ids) & set(hnsw_ids)) / len(flat_ids)


def evaluate():

    embeddings, product_mapping = load_embeddings()

    with open(GALLERY_IDS_PATH, "r", encoding="utf-8") as file:
        gallery_ids = set(map(str, json.load(file)))

    with open(TEST_IDS_PATH, "r", encoding="utf-8") as file:
        test_ids = set(map(str, json.load(file)))

    if gallery_ids & test_ids:
        raise ValueError("Gallery and testing products overlap.")

    if gallery_ids | test_ids != set(product_mapping.values()):
        raise ValueError("Dataset split and product mapping mismatch.")

    if not gallery_ids or not test_ids:
        raise ValueError("Gallery or testing dataset is empty.")

    metadata = pd.read_csv(
        METADATA_PATH,
        dtype={"product_id": str}
    )

    metadata = metadata.set_index("product_id")

    if not metadata.index.is_unique:
        raise ValueError("Duplicate product IDs in metadata.")

    categories = metadata["category"].to_dict()

    gallery_rows = [
        i for i in range(len(embeddings))
        if product_mapping[str(i)] in gallery_ids
    ]

    test_rows = [
        i for i in range(len(embeddings))
        if product_mapping[str(i)] in test_ids
    ]

    gallery_embeddings = embeddings[gallery_rows]
    test_embeddings = embeddings[test_rows]

    gallery_categories = [
        categories[product_mapping[str(i)]]
        for i in gallery_rows
    ]

    test_categories = [
        categories[product_mapping[str(i)]]
        for i in test_rows
    ]

    category_counts = Counter(gallery_categories)

    del embeddings

    print("Gallery products:", len(gallery_embeddings))
    print("Testing products:", len(test_embeddings))

    print("Building Flat index...", flush=True)
    flat_index = build_flat_index(gallery_embeddings)

    print("Building HNSW index...", flush=True)
    hnsw_index = build_hnsw_index(gallery_embeddings)

    del gallery_embeddings

    k = min(TOP_K, flat_index.ntotal)

    flat_precision = []
    flat_recall = []

    hnsw_precision = []
    hnsw_recall = []

    ann_recall = []

    flat_latencies = []
    hnsw_latencies = []

    for i, embedding in enumerate(test_embeddings):

        query = embedding.reshape(1, -1)

        query_category = test_categories[i]

        total_relevant = category_counts[query_category]

        # Flat similarity search and latency
        start = time.perf_counter()

        _, flat_indices = flat_index.search(query, k)

        flat_latencies.append(
            (time.perf_counter() - start) * 1000
        )

        # HNSW similarity search and latency
        start = time.perf_counter()

        _, hnsw_indices = hnsw_index.search(query, k)

        hnsw_latencies.append(
            (time.perf_counter() - start) * 1000
        )

        flat_ids = [
            int(idx)
            for idx in flat_indices[0]
            if idx >= 0
        ]

        hnsw_ids = [
            int(idx)
            for idx in hnsw_indices[0]
            if idx >= 0
        ]

        flat_relevant = sum(
            gallery_categories[idx] == query_category
            for idx in flat_ids
        )

        hnsw_relevant = sum(
            gallery_categories[idx] == query_category
            for idx in hnsw_ids
        )

        flat_precision.append(
            precision_at_k(flat_relevant, k)
        )

        flat_recall.append(
            recall_at_k(flat_relevant, total_relevant)
        )

        hnsw_precision.append(
            precision_at_k(hnsw_relevant, k)
        )

        hnsw_recall.append(
            recall_at_k(hnsw_relevant, total_relevant)
        )

        ann_recall.append(
            hnsw_recall_at_k(flat_ids, hnsw_ids)
        )

        if (i + 1) % 500 == 0:
            print(
                f"Evaluated {i + 1}/{len(test_embeddings)} queries",
                flush=True
            )

    print("\n========== EVALUATION RESULTS ==========")

    print("\nFlat Index")
    print(f"Precision@{k}: {np.mean(flat_precision):.4f}")
    print(f"Recall@{k}: {np.mean(flat_recall):.4f}")

    print("\nHNSW Index")
    print(f"Precision@{k}: {np.mean(hnsw_precision):.4f}")
    print(f"Recall@{k}: {np.mean(hnsw_recall):.4f}")

    print("\nHNSW vs Flat")
    print(f"ANN Recall@{k}: {np.mean(ann_recall):.4f}")

    print("\n========== SEARCH LATENCY ==========")

    print(
        f"Flat Average Latency: "
        f"{np.mean(flat_latencies):.4f} ms"
    )

    print(
        f"HNSW Average Latency: "
        f"{np.mean(hnsw_latencies):.4f} ms"
    )

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    evaluate()