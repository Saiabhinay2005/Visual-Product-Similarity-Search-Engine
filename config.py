
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRAINED_DIR = BASE_DIR / "trained"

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

