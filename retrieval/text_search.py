from config import TOP_K


def filter_products(metadata, category=None, color=None, gender=None):

    products = metadata

    # Apply selected metadata filters
    for column, value in (
        ("category", category),
        ("color", color),
        ("gender", gender)
    ):
        if value:
            products = products[
                products[column].str.lower() == value.strip().lower()
            ]

    return products


def search_text(metadata, text, top_k=TOP_K,
                category=None, color=None, gender=None):

    if not text.strip():
        raise ValueError("Enter a text query.")

    if type(top_k) is not int or top_k <= 0:
        raise ValueError("Top-K must be a positive integer.")

    # Filter products before ranking
    products = filter_products(metadata, category, color, gender).copy()

    names = products["product_name"].str.lower()
    categories = products["category"].str.lower()
    descriptions = products["description"].fillna("").str.lower()

    # Give higher importance to product name and category
    words = set(text.lower().split())

    products["text_score"] = sum(
        0.6 * names.str.contains(word, regex=False).astype(int) +
        0.3 * categories.str.contains(word, regex=False).astype(int) +
        0.1 * descriptions.str.contains(word, regex=False).astype(int)
        for word in words
    ) / len(words)

    # Rank matching products and remove duplicates
    products = products[products["text_score"] > 0]
    products = products.sort_values("text_score", ascending=False)
    products = products.drop_duplicates(subset="product_name")

    return products.head(top_k).reset_index().to_dict("records")