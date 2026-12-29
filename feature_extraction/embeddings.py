import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from config import (
    BATCH_SIZE,
    DATA_DIR,
    DATASET_NAME,
    EMBEDDING_DIM,
    EMBEDDINGS_PATH,
    METADATA_PATH,
    PRODUCT_MAPPING_PATH,
    CLIP_EMBEDDING_DIM,
    CLIP_EMBEDDINGS_PATH,
    CLIP_PRODUCT_MAPPING_PATH,
)
from feature_extraction.feature_extractor import FeatureExtractor
from feature_extraction.normalize_embeddings import l2_normalize
from preprocessing.preprocess import preprocess_image

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional dependency
    tqdm = None


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

REQUIRED_METADATA_COLUMNS = ("product_id", "image_path")


def resolve_image_path(image_dir: Path, filename: str) -> Path:
    """Safely resolve an image filename inside image_dir."""
    if not filename or pd.isna(filename):
        raise ValueError("Missing image filename in metadata.")

    filename = str(filename).strip()
    image_name = Path(filename)

    if (
        image_name.name != filename
        or image_name.is_absolute()
        or "/" in filename
        or "\\" in filename
    ):
        raise ValueError(f"Unsafe or invalid image path: {filename!r}")

    return image_dir / image_name


def resolve_image_dir(
    image_dir: Path | str | None = None,
    download: bool = False,
) -> Path:
    """Locate the product images directory or download it via kagglehub."""
    if image_dir is not None:
        resolved = Path(image_dir)
        if not resolved.is_dir():
            raise FileNotFoundError(f"Image directory not found: {resolved}")
        return resolved

    candidates = [DATA_DIR / "images", DATA_DIR / "data"]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate

    if download:
        import kagglehub

        logger.info("Downloading dataset via kagglehub: %s", DATASET_NAME)
        root = Path(kagglehub.dataset_download(DATASET_NAME))
        for candidate in (root / "data", root / "images", root):
            if candidate.is_dir():
                return candidate
        raise FileNotFoundError(f"Downloaded dataset has no image folder: {root}")

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Image directory not found (checked: {searched}). "
        "Pass --image-dir <path> or --download."
    )


def load_products(
    metadata_path: Path = METADATA_PATH,
    limit: int | None = None,
) -> pd.DataFrame:
    """Load and validate cleaned product metadata while preserving row order."""
    metadata_path = Path(metadata_path)
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_path}")

    df = pd.read_csv(
        metadata_path,
        dtype={"product_id": str, "image_path": str},
        low_memory=False,
    )

    if df.empty:
        raise ValueError(f"Metadata CSV is empty: {metadata_path}")

    missing_cols = [col for col in REQUIRED_METADATA_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required metadata columns: {missing_cols}")

    if df["product_id"].isna().any() or df["image_path"].isna().any():
        raise ValueError("Metadata contains missing product_id or image_path values.")

    df["product_id"] = df["product_id"].astype(str).str.strip()
    df["image_path"] = df["image_path"].astype(str).str.strip()

    if (df["product_id"] == "").any() or (df["image_path"] == "").any():
        raise ValueError("Metadata contains blank product_id or image_path values.")

    duplicate_count = int(df["product_id"].duplicated().sum())
    if duplicate_count > 0:
        raise ValueError(f"Metadata contains {duplicate_count} duplicate product_id values.")

    if limit is not None:
        if limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")
        df = df.iloc[:limit].copy()

    return df.reset_index(drop=True)


class ProductImageDataset(Dataset):
    """Load product images in exact metadata order."""

    def __init__(self, image_paths: list[str], image_dir: Path,
                 model_name="resnet50"):

        self.image_dir = Path(image_dir)
        self.model_name = model_name

        self.resolved_paths = [
            resolve_image_path(self.image_dir, filename)
            for filename in image_paths
        ]

    def __len__(self) -> int:
        return len(self.resolved_paths)

    def __getitem__(self, index: int):

        path = self.resolved_paths[index]

        with Image.open(path) as img:
            img.load()

            # CLIP applies its own preprocessing
            if self.model_name == "clip":
                return img.convert("RGB")

            return preprocess_image(img)


def collate_images(images):
    return images


def validate_embeddings(
    embeddings: np.ndarray,
    product_ids: list[str],
    expected_dim: int = EMBEDDING_DIM,
    norm_tol: float = 1e-5,
) -> dict:
    """Validate embedding shape, dtype, finiteness, norms, and ID alignment."""
    if not isinstance(embeddings, np.ndarray):
        raise TypeError(f"Embeddings must be a numpy.ndarray, got {type(embeddings)}")

    if embeddings.ndim != 2:
        raise ValueError(f"Embeddings must be 2D, got shape {embeddings.shape}")

    num_vectors, dim = embeddings.shape
    if dim != expected_dim:
        raise ValueError(f"Expected embedding dim {expected_dim}, got {dim}")

    if embeddings.dtype != np.float32:
        raise ValueError(f"Expected dtype float32, got {embeddings.dtype}")

    if num_vectors != len(product_ids):
        raise ValueError(
            f"Row count ({num_vectors}) does not match product IDs ({len(product_ids)})"
        )

    if len(set(product_ids)) != len(product_ids):
        raise ValueError("Product IDs contain duplicates.")

    invalid_finite_mask = ~np.isfinite(embeddings).all(axis=1)
    invalid_finite_count = int(invalid_finite_mask.sum())
    if invalid_finite_count > 0:
        bad_indices = np.where(invalid_finite_mask)[0][:5].tolist()
        raise ValueError(
            f"Found {invalid_finite_count} vectors with NaN/Inf values (sample rows: {bad_indices})"
        )

    norms = np.linalg.norm(embeddings, axis=1)
    zero_norm_mask = norms <= 1e-6
    zero_norm_count = int(zero_norm_mask.sum())
    if zero_norm_count > 0:
        bad_indices = np.where(zero_norm_mask)[0][:5].tolist()
        raise ValueError(
            f"Found {zero_norm_count} zero/near-zero vectors (sample rows: {bad_indices})"
        )

    max_norm_error = float(np.max(np.abs(norms - 1.0)))
    if max_norm_error > norm_tol:
        raise ValueError(
            f"Embeddings are not properly L2-normalized (max |norm - 1| = {max_norm_error:.6g})"
        )

    return {
        "num_embeddings": int(num_vectors),
        "embedding_dim": int(dim),
        "dtype": str(embeddings.dtype),
        "nan_or_inf_vectors": invalid_finite_count,
        "zero_norm_vectors": zero_norm_count,
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
        "norm_mean": float(norms.mean()),
        "max_norm_error": max_norm_error,
    }


def save_outputs(
    embeddings: np.ndarray,
    product_ids: list[str],
    output_path: Path = EMBEDDINGS_PATH,
    mapping_path: Path = PRODUCT_MAPPING_PATH,
) -> None:
    """Save embeddings (.npy) and index-to-product_id mapping (.json)."""
    output_path = Path(output_path)
    mapping_path = Path(mapping_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mapping_path.parent.mkdir(parents=True, exist_ok=True)

    np.save(output_path, embeddings)

    product_mapping = {str(idx): str(pid) for idx, pid in enumerate(product_ids)}
    with open(mapping_path, "w", encoding="utf-8") as file:
        json.dump(product_mapping, file, indent=2)

    logger.info("Saved embeddings: %s (shape=%s, dtype=%s)", output_path, embeddings.shape, embeddings.dtype)
    logger.info("Saved product mapping: %s (%d entries)", mapping_path, len(product_mapping))


def default_num_workers() -> int:
    """Use worker processes on Linux/Colab, single-process on Windows for reliability."""
    return 0 if os.name == "nt" else 2


def generate_embeddings(
    metadata_path: Path = METADATA_PATH,
    image_dir: Path | str | None = None,
    output_path: Path | None = None,
    mapping_path: Path | None = None,
    batch_size: int = BATCH_SIZE,
    num_workers: int | None = None,
    limit: int | None = None,
    use_amp: bool = False,
    download: bool = False,
    extractor: FeatureExtractor | None = None,
    model_name: str = "resnet50",
) -> tuple[np.ndarray, list[str], dict]:
    """Extract, normalize, validate, and save product embeddings."""
    if model_name == "resnet50":
        embedding_dim = EMBEDDING_DIM
        default_output = EMBEDDINGS_PATH
        default_mapping = PRODUCT_MAPPING_PATH
    elif model_name == "clip":
        embedding_dim = CLIP_EMBEDDING_DIM
        default_output = CLIP_EMBEDDINGS_PATH
        default_mapping = CLIP_PRODUCT_MAPPING_PATH
    else:
        raise ValueError("Invalid model name.")

    # Protect full catalogue files during limited test runs.
    if limit is not None and (
        output_path is None or mapping_path is None
        or Path(output_path).resolve() in {EMBEDDINGS_PATH.resolve(), CLIP_EMBEDDINGS_PATH.resolve()}
        or Path(mapping_path).resolve() in {PRODUCT_MAPPING_PATH.resolve(), CLIP_PRODUCT_MAPPING_PATH.resolve()}
    ):
        raise ValueError("Specify separate output paths when using --limit.")

    output_path = output_path or default_output
    mapping_path = mapping_path or default_mapping

    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    products = load_products(metadata_path=metadata_path, limit=limit)
    resolved_image_dir = resolve_image_dir(image_dir=image_dir, download=download)
    product_ids = products["product_id"].tolist()
    image_paths = products["image_path"].tolist()
    total_products = len(products)

    if num_workers is None:
        num_workers = default_num_workers()

    logger.info("Loaded %d products from %s", total_products, metadata_path)
    logger.info("Using image directory: %s", resolved_image_dir)

    if extractor is None:
        extractor = FeatureExtractor(model_name)

    device = extractor.device
    is_cuda = device.type == "cuda"
    amp_enabled = bool(use_amp and is_cuda)

    if is_cuda:
        torch.backends.cudnn.benchmark = True
        logger.info("Using GPU: %s (amp=%s)", torch.cuda.get_device_name(0), amp_enabled)
    else:
        logger.info("Using CPU (amp disabled)")

    dataset = ProductImageDataset(
        image_paths=image_paths, image_dir=resolved_image_dir, model_name=model_name
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,  # Preserve exact row alignment with metadata and product_ids
        num_workers=num_workers,
        pin_memory=is_cuda and model_name == "resnet50",
        collate_fn=collate_images if model_name == "clip" else None,
        persistent_workers=num_workers > 0,
    )

    # Pre-allocate output matrix to avoid keeping batches in a list and vstacking.
    embeddings = np.empty((total_products, embedding_dim), dtype=np.float32)

    start_time = time.perf_counter()
    offset = 0
    num_batches = len(dataloader)
    iterator = (
        tqdm(dataloader, total=num_batches, desc="Extracting embeddings", unit="batch")
        if tqdm is not None
        else dataloader
    )

    with torch.inference_mode():
        for batch_idx, batch in enumerate(iterator, start=1):
            if model_name == "clip":
                with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=torch.float16):
                    features_np = extractor.extract_batch(batch)
            else:
                batch = batch.to(device, non_blocking=is_cuda)
                if amp_enabled:
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                        features = extractor.model(batch)
                else:
                    features = extractor.model(batch)
                features_np = features.float().cpu().numpy()

            if features_np.shape != (len(batch), embedding_dim):
                raise ValueError(f"Invalid feature shape: {features_np.shape}")

            batch_len = features_np.shape[0]
            embeddings[offset : offset + batch_len] = l2_normalize(features_np)
            offset += batch_len

            if tqdm is None and (batch_idx % 50 == 0 or batch_idx == num_batches):
                logger.info(
                    "Processed %d / %d products (%.1f%%)",
                    offset,
                    total_products,
                    offset / total_products * 100,
                )

    elapsed = time.perf_counter() - start_time
    throughput = total_products / elapsed if elapsed > 0 else 0.0
    logger.info(
        "Extraction completed: %d products in %.2fs (%.1f images/s)",
        total_products,
        elapsed,
        throughput,
    )

    stats = validate_embeddings(embeddings, product_ids, expected_dim=embedding_dim)
    stats["elapsed_seconds"] = round(elapsed, 2)
    stats["images_per_second"] = round(throughput, 1)
    logger.info("Validation passed: %s", stats)

    save_outputs(
        embeddings=embeddings,
        product_ids=product_ids,
        output_path=output_path,
        mapping_path=mapping_path,
    )

    return embeddings, product_ids, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate L2-normalized product embeddings."
    )
    parser.add_argument("--model", choices=["resnet50", "clip"], default="resnet50")
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH)
    parser.add_argument("--image-dir", type=Path, default=None)
    parser.add_argument("--download", action="store_true", help="Download dataset via kagglehub if missing.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--mapping-output", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N products for testing.")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA FP16 mixed precision for faster GPU inference.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_embeddings(
        metadata_path=args.metadata,
        image_dir=args.image_dir,
        output_path=args.output,
        mapping_path=args.mapping_output,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        limit=args.limit,
        use_amp=args.amp,
        download=args.download,
        model_name=args.model,
    )
