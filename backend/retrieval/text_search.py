import re

from config import TOP_K



def filter_products(metadata, category=None, color=None, gender=None):

    products = metadata

    # Apply selected metadata filters
    for column, value in (
        ("category", category),
        ("color", color),
        ("gender", gender)
    ):

        if value is None:
            continue

        # Convert a single filter into a list
        if isinstance(value, str):

            if not value.strip():
                continue

            values = [value]

        else:
            values = value

        # Normalize filter values
        values = [
            item.strip().lower()
            for item in values
            if item and item.strip()
        ]

        # Normalize the small set of distinct labels, preserving the original metadata.
        matches = [
            label for label in products[column].unique()
            if isinstance(label, str) and label.strip().lower() in values
        ]
        products = products[products[column].isin(matches)]

    return products


def search_text(
    metadata,
    text,
    top_k=TOP_K,
    category=None,
    color=None,
    gender=None
):

    if not text.strip():
        raise ValueError("Enter a text query.")

    if type(top_k) is not int or top_k <= 0:
        raise ValueError("Top-K must be a positive integer.")

    # Extract individual search words
    words = sorted(set(
        re.findall(r"\b\w+\b", text.lower())
    ))

    if not words:
        raise ValueError("Enter a valid text query.")

    # Filter products before ranking
    products = filter_products(
        metadata, category, color, gender
    ).copy()

    if products.empty:
        return []

    # Prepare searchable metadata
    names = products["product_name"].fillna("").str.lower()
    categories = products["category"].fillna("").str.lower()
    descriptions = products["description"].fillna("").str.lower()

    # Calculate weighted keyword similarity
    products["text_score"] = 0.0

    for word in words:

        # Match complete words instead of partial words
        pattern = rf"\b{re.escape(word)}\b"

        products["text_score"] += (
            0.6 * names.str.contains(pattern, na=False).astype(int)
            + 0.3 * categories.str.contains(pattern, na=False).astype(int)
            + 0.1 * descriptions.str.contains(pattern, na=False).astype(int)
        )

    # Normalize keyword score
    products["text_score"] /= len(words)

    # Remove products with no matching keywords
    products = products[products["text_score"] > 0]

    # Rank products by text score
    products = products.sort_values(
        "text_score",
        ascending=False,
        kind="stable"
    )

    # Remove duplicate names regardless of capitalization
    normalized_names = (
        products["product_name"]
        .fillna("")
        .str.strip()
        .str.lower()
    )

    products = products[~normalized_names.duplicated()]

    # Return Top-K products
    records = products.head(top_k).reset_index()

    # Convert missing metadata values to None
    records = records.astype(object).where(
        records.notna(), None
    )

    return records.to_dict("records")
