import hashlib
import json
from collections import defaultdict
import pandas as pd

from config import METADATA_PATH, GALLERY_IDS_PATH, TEST_IDS_PATH


def evaluation_split(metadata, gallery_ids, test_ids, image_dir):
    """Clean the historical split in memory, keeping gallery photos first."""
    from feature_extraction.embeddings import resolve_image_dir, resolve_image_path

    if gallery_ids & test_ids or gallery_ids | test_ids != set(metadata.index):
        raise ValueError("Expected disjoint splits covering the metadata.")

    root = resolve_image_dir(image_dir)
    by_size = defaultdict(list)
    for pid, filename in metadata["image_path"].items():
        path = resolve_image_path(root, filename)
        by_size[path.stat().st_size].append((pid, path))

    # Only files of equal length can be byte-identical.
    groups = defaultdict(list)
    for files in by_size.values():
        if len(files) > 1:
            for pid, path in files:
                with path.open("rb") as stream:
                    groups[hashlib.sha256(stream.read()).digest()].append(pid)

    excluded = set()
    leaked = conflicts = 0
    for ids in groups.values():
        if len(ids) < 2:
            continue
        gallery = gallery_ids.intersection(ids)
        if gallery:
            leaked += len(ids) - len(gallery)
        # Do not pick a ground truth arbitrarily for conflicting annotations.
        if metadata.loc[ids, ["category", "color"]].nunique(dropna=False).gt(1).any():
            conflicts += 1
            excluded.update(ids)
        else:
            excluded.update(set(ids) - {min(gallery or ids)})

    print("Test photos also in gallery:", leaked)
    print("Conflicting photo groups excluded:", conflicts)
    return gallery_ids - excluded, test_ids - excluded


def split_dataset():
    metadata = pd.read_csv(METADATA_PATH)

    gallery_ids = []
    test_ids = []

    for category, group in metadata.groupby("category"):
        group = group.sample(frac=1, random_state=42)

        if len(group) == 1:
            gallery_ids.extend(group["product_id"].tolist())
            continue

        test_count = max(1, round(len(group) * 0.2))

        test_ids.extend(
            group.iloc[:test_count]["product_id"].tolist()
        )

        gallery_ids.extend(
            group.iloc[test_count:]["product_id"].tolist()
        )

    assert not set(gallery_ids).intersection(test_ids)
    assert len(gallery_ids) + len(test_ids) == len(metadata)

    with open(GALLERY_IDS_PATH, "w") as file:
        json.dump(gallery_ids, file)

    with open(TEST_IDS_PATH, "w") as file:
        json.dump(test_ids, file)

    print("Total products:", len(metadata))
    print("Total categories:", metadata["category"].nunique())
    print("Gallery products:", len(gallery_ids))
    print("Test products:", len(test_ids))
    print("Overlapping IDs:", len(set(gallery_ids) & set(test_ids)))
    print("Dataset splitting completed successfully.")


if __name__ == "__main__":
    split_dataset()
