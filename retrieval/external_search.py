import os
from io import BytesIO

import requests
from dotenv import load_dotenv
from PIL import Image

from config import BASE_DIR, TOP_K

load_dotenv(BASE_DIR / ".env")

SEARCH_URL = "https://serpapi.com/search.json"
UPLOAD_URL = "https://serpapi.com/image"


def upload_image(image, api_key):
    """Compress and upload an image to SerpAPI."""

    image = image.convert("RGB")
    image.thumbnail((1024, 1024))

    buffer = BytesIO()

    # Keep the uploaded image below the API size limit
    for quality in (90, 70, 50, 30):
        buffer.seek(0)
        buffer.truncate(0)
        image.save(buffer, format="JPEG", quality=quality)

        if buffer.tell() <= 500_000:
            break
    else:
        raise ValueError("Image exceeds the upload size limit.")

    response = requests.post(
        UPLOAD_URL,
        files={
            "image": (
                "query.jpg",
                buffer.getvalue(),
                "image/jpeg"
            )
        },
        data={"api_key": api_key},
        timeout=60
    )

    if not response.ok:
        raise ValueError("Online image upload failed.")

    data = response.json()

    if not data.get("image_id"):
        raise ValueError("Image upload did not return an image ID.")

    return data["image_id"]


def search_online(image=None, image_url="", text="", top_k=TOP_K):
    """Search online using an image, URL, text or combined input."""

    api_key = os.getenv("SERPAPI_API_KEY")
    text = text.strip()
    image_url = image_url.strip()

    if not api_key:
        raise ValueError("SerpAPI key is not configured.")

    if image is not None and image_url:
        raise ValueError("Provide either an image or an image URL.")

    if image is None and not image_url and not text:
        raise ValueError("Provide an image, image URL or text.")

    if type(top_k) is not int or top_k <= 0:
        raise ValueError("Top-K must be a positive integer.")

    params = {
        "api_key": api_key,
        "gl": "in",
        "hl": "en"
    }

    # Image and combined image-text search
    if image is not None or image_url:

        params["engine"] = "google_lens"
        params["type"] = "visual_matches"

        if image is not None:
            params["image_id"] = upload_image(image, api_key)
        else:
            params["url"] = image_url

        if text:
            params["q"] = text

        result_key = "visual_matches"

    # Text-only product search
    else:
        params["engine"] = "google_shopping"
        params["q"] = text

        result_key = "shopping_results"

    response = requests.get(
        SEARCH_URL,
        params=params,
        timeout=60
    )

    if not response.ok:
        raise ValueError(
            f"Online search failed (HTTP {response.status_code})."
        )

    data = response.json()

    if data.get("error"):
        raise ValueError("SerpAPI could not complete the search.")

    results = []
    seen_titles = set()

    # Convert API results into a common format
    for product in data.get(result_key, []):

        title = product.get("title", "").strip()
        link = product.get("product_link") or product.get("link")

        if not title or not link:
            continue

        if title.lower() in seen_titles:
            continue

        seen_titles.add(title.lower())

        price = product.get("price")

        if isinstance(price, dict):
            price = price.get("value")

        results.append({
            "product_name": title,
            "image_url": product.get("thumbnail"),
            "source": product.get("source"),
            "price": price,
            "product_url": link
        })

        if len(results) == top_k:
            break

    return results