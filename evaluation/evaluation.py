import argparse
import json
import time
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, accuracy_score
from evaluation.split_dataset import evaluation_split

from config import (
    BASE_DIR,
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


def save_confusion_matrix(
    actual_categories,
    predicted_categories,
    labels,
    output_dir,
    index_name
):

    # Generate complete confusion matrix
    matrix = confusion_matrix(
        actual_categories,
        predicted_categories,
        labels=labels
    )

    df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )

    # Save complete confusion matrix as CSV
    df.to_csv(
        output_dir / f"{index_name}_confusion_matrix.csv",
        index_label="Actual Category"
    )

    # Select ten categories with the most test samples
    top_categories = df.sum(axis=1).nlargest(10).index

    top_matrix = df.loc[top_categories, top_categories].copy()

    # Include predictions outside the selected categories
    top_matrix["Other"] = (
        df.loc[top_categories].sum(axis=1)
        - top_matrix.sum(axis=1)
    )

    # Generate readable confusion matrix
    fig, ax = plt.subplots(figsize=(14, 10))

    image = ax.imshow(top_matrix, cmap="Blues")

    fig.colorbar(image, ax=ax, label="Prediction Count")

    ax.set_xticks(range(len(top_matrix.columns)))
    ax.set_yticks(range(len(top_matrix.index)))

    ax.set_xticklabels(
        top_matrix.columns,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(top_matrix.index)

    # Display prediction counts inside cells
    max_value = top_matrix.to_numpy().max()

    for i in range(top_matrix.shape[0]):
        for j in range(top_matrix.shape[1]):

            value = top_matrix.iloc[i, j]

            ax.text(
                j, i, str(value),
                ha="center",
                va="center",
                color="white" if value > max_value / 2 else "black"
            )

    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("Actual Category")

    model_name = output_dir.parent.name.upper()

    ax.set_title(
        f"{model_name} {index_name.upper()} - Top 10 Categories"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{index_name}_top10_confusion_matrix.png",
        dpi=200
    )

    plt.close(fig)


def evaluate(model_name="resnet50", image_dir=None):

    # Load embeddings and mapping for the selected model
    embeddings, product_mapping = load_embeddings(model_name)

    # Load gallery and testing product IDs
    with open(GALLERY_IDS_PATH, "r", encoding="utf-8") as file:
        gallery_ids = set(map(str, json.load(file)))

    with open(TEST_IDS_PATH, "r", encoding="utf-8") as file:
        test_ids = set(map(str, json.load(file)))

    # Validate dataset split
    if gallery_ids & test_ids:
        raise ValueError("Gallery and testing products overlap.")

    if (gallery_ids | test_ids != set(product_mapping.values())
            or len(gallery_ids) + len(test_ids) != len(embeddings)):
        raise ValueError("Dataset split and product mapping mismatch.")

    if not gallery_ids or not test_ids:
        raise ValueError("Gallery or testing dataset is empty.")

    # Load product metadata
    metadata = pd.read_csv(
        METADATA_PATH,
        dtype={"product_id": str}
    ).set_index("product_id")

    if not metadata.index.is_unique:
        raise ValueError("Duplicate product IDs in metadata.")

    gallery_ids, test_ids = evaluation_split(metadata, gallery_ids, test_ids, image_dir)
    if not gallery_ids or not test_ids:
        raise ValueError("No usable gallery or test images after deduplication.")
    categories = metadata["category"].to_dict()
    colors = metadata["color"].fillna("Unknown").to_dict()

    # Identify gallery and test embedding rows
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

    # Get categories of gallery and testing products
    gallery_categories = [
        categories[product_mapping[str(i)]]
        for i in gallery_rows
    ]

    test_categories = [
        categories[product_mapping[str(i)]]
        for i in test_rows
    ]

    # Count relevant gallery products in each category
    category_counts = Counter(gallery_categories)
    gallery_colors = [colors[product_mapping[str(i)]] for i in gallery_rows]
    color_counts = {"flat": Counter(), "hnsw": Counter()}

    del embeddings

    print("Model:", model_name)
    print("Embedding dimensions:", gallery_embeddings.shape[1])
    print("Gallery products:", len(gallery_embeddings))
    print("Testing products:", len(test_embeddings))
    print("Total categories:", len(set(categories.values())))

    # Build indexes using only gallery embeddings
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

    # Store Top-1 predicted categories
    flat_predictions = []
    hnsw_predictions = []

    # Warm up both indexes before measuring latency
    warmup_query = test_embeddings[0].reshape(1, -1)

    flat_index.search(warmup_query, k)
    hnsw_index.search(warmup_query, k)

    # Evaluate every test product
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

        # Get valid retrieved vector IDs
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

        # Exact metadata agreement over pairs with two known color labels.
        color = colors[product_mapping[str(test_rows[i])]]
        if color != "Unknown":
            for name, ids in (("flat", flat_ids), ("hnsw", hnsw_ids)):
                color_counts[name].update(
                    gallery_colors[idx] == color for idx in ids
                    if gallery_colors[idx] != "Unknown"
                )

        # Get Top-1 predicted categories
        flat_predictions.append(
            gallery_categories[flat_ids[0]]
            if flat_ids else "No Result"
        )

        hnsw_predictions.append(
            gallery_categories[hnsw_ids[0]]
            if hnsw_ids else "No Result"
        )

        # Count retrieved products matching the query category
        flat_relevant = sum(
            gallery_categories[idx] == query_category
            for idx in flat_ids
        )

        hnsw_relevant = sum(
            gallery_categories[idx] == query_category
            for idx in hnsw_ids
        )

        # Calculate Flat precision and recall
        flat_precision.append(
            precision_at_k(flat_relevant, k)
        )

        flat_recall.append(
            recall_at_k(flat_relevant, total_relevant)
        )

        # Calculate HNSW precision and recall
        hnsw_precision.append(
            precision_at_k(hnsw_relevant, k)
        )

        hnsw_recall.append(
            recall_at_k(hnsw_relevant, total_relevant)
        )

        # Compare approximate HNSW results with exact Flat results
        ann_recall.append(
            hnsw_recall_at_k(flat_ids, hnsw_ids)
        )

        # Display evaluation progress
        if (i + 1) % 500 == 0 or i + 1 == len(test_embeddings):
            print(
                f"Evaluated {i + 1}/{len(test_embeddings)} queries",
                flush=True
            )

    # Calculate Top-1 category accuracy
    flat_accuracy = accuracy_score(
        test_categories,
        flat_predictions
    )

    hnsw_accuracy = accuracy_score(
        test_categories,
        hnsw_predictions
    )

    # Calculate latency metrics
    flat_avg = np.mean(flat_latencies)
    hnsw_avg = np.mean(hnsw_latencies)

    flat_p95 = np.percentile(flat_latencies, 95)
    hnsw_p95 = np.percentile(hnsw_latencies, 95)

    speedup = flat_avg / hnsw_avg

    # Display evaluation results
    print("\n========== EVALUATION RESULTS ==========")
    print("Model:", model_name)

    print("\nFlat Index")
    print(f"Top-1 Accuracy: {flat_accuracy * 100:.2f}%")
    print(f"Precision@{k}: {np.mean(flat_precision):.4f}")
    print(f"Recall@{k}: {np.mean(flat_recall):.4f}")

    print("\nHNSW Index")
    print(f"Top-1 Accuracy: {hnsw_accuracy * 100:.2f}%")
    print(f"Precision@{k}: {np.mean(hnsw_precision):.4f}")
    print(f"Recall@{k}: {np.mean(hnsw_recall):.4f}")

    print("\nHNSW vs Flat")
    print(f"ANN Recall@{k}: {np.mean(ann_recall):.4f}")

    print("\n========== SEARCH LATENCY ==========")

    print(f"Flat Average Latency: {flat_avg:.4f} ms")
    print(f"Flat P95 Latency: {flat_p95:.4f} ms")

    print(f"HNSW Average Latency: {hnsw_avg:.4f} ms")
    print(f"HNSW P95 Latency: {hnsw_p95:.4f} ms")

    print(f"HNSW Speedup: {speedup:.2f}x")

    # Use consistent labels for both confusion matrices
    labels = sorted(set(categories.values()))

    if "No Result" in flat_predictions or "No Result" in hnsw_predictions:
        labels.append("No Result")

    # Create model-specific evaluation output directory
    output_dir = BASE_DIR / "benchmark" / "duplicate_aware" / model_name / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "model": model_name, "dimensions": test_embeddings.shape[1], "k": k,
        "gallery": len(gallery_ids), "queries": len(test_ids),
        "queries_without_gallery_category": sum(category_counts[c] == 0 for c in test_categories),
        "ann_recall_at_k": np.mean(ann_recall),
    }
    for name, accuracy, precision, recall, avg, p95 in (
        ("flat", flat_accuracy, flat_precision, flat_recall, flat_avg, flat_p95),
        ("hnsw", hnsw_accuracy, hnsw_precision, hnsw_recall, hnsw_avg, hnsw_p95),
    ):
        counts = color_counts[name]
        pairs = sum(counts.values())
        results[name] = {
            "top1_category": accuracy, "precision_at_k": np.mean(precision),
            "recall_at_k": np.mean(recall), "mean_ms": avg, "p95_ms": p95,
            "known_color_pairs": pairs, "color_matches": counts[True],
            "color_agreement": counts[True] / pairs if pairs else None,
        }
    (output_dir / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Save Flat confusion matrix
    save_confusion_matrix(
        test_categories,
        flat_predictions,
        labels,
        output_dir,
        "flat"
    )

    # Save HNSW confusion matrix
    save_confusion_matrix(
        test_categories,
        hnsw_predictions,
        labels,
        output_dir,
        "hnsw"
    )

    print("\n========== CONFUSION MATRICES ==========")
    print("Matrix dimensions:", len(labels), "x", len(labels))
    print("Confusion matrices saved to:", output_dir)

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["resnet50", "clip"],
        default="resnet50"
    )

    parser.add_argument("--image-dir", help="Local catalogue images for duplicate checks")
    args = parser.parse_args()

    evaluate(args.model, args.image_dir)
