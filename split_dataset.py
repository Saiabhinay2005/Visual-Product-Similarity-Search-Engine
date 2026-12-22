import json
import pandas as pd

from config import METADATA_PATH, TRAINED_DIR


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

    with open(TRAINED_DIR / "gallery_ids.json", "w") as file:
        json.dump(gallery_ids, file)

    with open(TRAINED_DIR / "test_ids.json", "w") as file:
        json.dump(test_ids, file)

    print("Total products:", len(metadata))
    print("Total categories:", metadata["category"].nunique())
    print("Gallery products:", len(gallery_ids))
    print("Test products:", len(test_ids))
    print("Overlapping IDs:", len(set(gallery_ids) & set(test_ids)))
    print("Dataset splitting completed successfully.")


if __name__ == "__main__":
    split_dataset()