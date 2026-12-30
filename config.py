
import os
from pathlib import Path
from dotenv import load_dotenv

# Project directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRAINED_DIR = BASE_DIR / "trained"

# Load environment variables from .env
load_dotenv(BASE_DIR / ".env")

# Dataset
DATASET_NAME = "nirmalsankalana/fashion-product-text-images-dataset"

# Image preprocessing and feature extraction
IMAGE_SIZE = 224
EMBEDDING_DIM = 2048
BATCH_SIZE = 64

# FAISS HNSW parameters
HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH = 64

# Similarity search
TOP_K = 5
MIN_SIMILARITY_SCORE = 0.5

# Generated files
METADATA_PATH = TRAINED_DIR / "metadata.csv"
EMBEDDINGS_PATH = TRAINED_DIR / "embeddings.npy"
PRODUCT_MAPPING_PATH = TRAINED_DIR / "product_mapping.json"
HNSW_INDEX_PATH = TRAINED_DIR / "hnsw_index.faiss"
FLAT_INDEX_PATH = TRAINED_DIR / "flat_index.faiss"

# Dataset split files
GALLERY_IDS_PATH = TRAINED_DIR / "gallery_ids.json"
TEST_IDS_PATH = TRAINED_DIR / "test_ids.json"

# Email configuration
MAIL_USERNAME = os.getenv("MAIL_USERNAME")
MAIL_PASSWORD = os.getenv("MAIL_PASSWORD")
MAIL_FROM = os.getenv("MAIL_FROM")
MAIL_PORT = int(os.getenv("MAIL_PORT", "587"))
MAIL_SERVER = os.getenv("MAIL_SERVER", "smtp.gmail.com")
MAIL_STARTTLS = os.getenv("MAIL_STARTTLS", "True").lower() == "true"
MAIL_SSL_TLS = os.getenv("MAIL_SSL_TLS", "False").lower() == "true"
