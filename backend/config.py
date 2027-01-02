import os
from pathlib import Path

# Project directories
BACKEND_DIR = Path(__file__).resolve().parent
BASE_DIR = BACKEND_DIR.parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
RESNET50_DIR = OUTPUTS_DIR / "resnet50"
CLIP_DIR = OUTPUTS_DIR / "clip"

# Dataset
DATASET_NAME = "nirmalsankalana/fashion-product-text-images-dataset"

# Image preprocessing and feature extraction
IMAGE_SIZE = 224
EMBEDDING_DIM = 2048
CLIP_EMBEDDING_DIM = 512
BATCH_SIZE = 64

# FAISS HNSW parameters
HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH = 64

# Similarity search
TOP_K = 5
MIN_SIMILARITY_SCORE = 0.5

# Common dataset files
METADATA_PATH = OUTPUTS_DIR / "metadata.csv"
GALLERY_IDS_PATH = OUTPUTS_DIR / "gallery_ids.json"
TEST_IDS_PATH = OUTPUTS_DIR / "test_ids.json"

# ResNet50 generated files
EMBEDDINGS_PATH = RESNET50_DIR / "embeddings.npy"
PRODUCT_MAPPING_PATH = RESNET50_DIR / "product_mapping.json"
HNSW_INDEX_PATH = RESNET50_DIR / "hnsw_index.faiss"
FLAT_INDEX_PATH = RESNET50_DIR / "flat_index.faiss"

# CLIP generated files
CLIP_EMBEDDINGS_PATH = CLIP_DIR / "embeddings.npy"
CLIP_PRODUCT_MAPPING_PATH = CLIP_DIR / "product_mapping.json"
CLIP_HNSW_INDEX_PATH = CLIP_DIR / "hnsw_index.faiss"
CLIP_FLAT_INDEX_PATH = CLIP_DIR / "flat_index.faiss"
# Object detection settings
DETECTION_MODEL = "IDEA-Research/grounding-dino-tiny"

DETECTION_THRESHOLD = 0.25
DETECTION_TEXT_THRESHOLD = 0.25
DETECTION_NMS_THRESHOLD = 0.40

DETECTION_LABEL_BONUS = 0.03
DETECTION_CONTAINMENT_THRESHOLD = 0.90

DETECTION_CATEGORIES = [
    "shirt", "t-shirt", "jeans", "trousers",
    "shorts", "shoes", "belt", "wristwatch",
    "handbag", "sunglasses", "dress", "jacket",
    "skirt", "hat"
]
# Category-specific detection confidence thresholds
DETECTION_CATEGORY_THRESHOLDS = {
    "sunglasses": 0.40
}
# Map detected objects to dataset categories
DETECTION_CATEGORY_MAP = {
    "shirt": ["Shirts"],

    "t-shirt": ["Tshirts", "Lounge Tshirts"],

    "jeans": ["Jeans", "Jeggings"],

    "trousers": ["Trousers"],

    "shorts": ["Shorts", "Lounge Shorts"],

   "shoes": [
    "Casual Shoes",
    "Formal Shoes",
    "Sports Shoes"
],

    "belt": ["Belts"],

    "wristwatch": ["Watches"],

    "handbag": ["Handbags", "Clutches"],

    "sunglasses": ["Sunglasses"],

    "dress": ["Dresses"],

    "jacket": [
        "Jackets",
        "Blazers",
        "Nehru Jackets",
        "Rain Jacket"
    ],

    "skirt": ["Skirts"],
    "hat": ["Hat", "Caps"],
    "scarf": ["Scarves"]
}
# Email configuration
MAIL_USERNAME = os.getenv("MAIL_USERNAME")
MAIL_PASSWORD = os.getenv("MAIL_PASSWORD")
MAIL_FROM = os.getenv("MAIL_FROM")
MAIL_PORT = int(os.getenv("MAIL_PORT", "587"))
MAIL_SERVER = os.getenv("MAIL_SERVER", "smtp.gmail.com")
MAIL_STARTTLS = os.getenv("MAIL_STARTTLS", "True").lower() == "true"
MAIL_SSL_TLS = os.getenv("MAIL_SSL_TLS", "False").lower() == "true"
