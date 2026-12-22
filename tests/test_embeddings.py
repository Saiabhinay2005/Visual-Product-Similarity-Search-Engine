import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from config import EMBEDDING_DIM
from embeddings import (
    generate_embeddings,
    load_products,
    resolve_image_path,
    save_outputs,
    validate_embeddings,
)
from normalize_embeddings import l2_normalize


class DummyExtractor:
    """Deterministic lightweight extractor for unit tests (avoids downloading weights)."""

    def __init__(self, embedding_dim: int = EMBEDDING_DIM):
        self.device = torch.device("cpu")
        self.embedding_dim = embedding_dim
        self.model = self._make_model(embedding_dim)

    @staticmethod
    def _make_model(embedding_dim: int):
        class DeterministicModel(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # Derive deterministic, distinct, non-zero vectors from image channel means.
                means = x.mean(dim=(2, 3))  # (B, 3)
                basis = torch.linspace(1.0, 2.0, embedding_dim, device=x.device).unsqueeze(0)
                return means[:, :1] * basis + means[:, 1:2] + 0.5 * means[:, 2:3] + 1.0

        return DeterministicModel().eval()


def _create_sample_dataset(tmp_path: Path, count: int = 5) -> tuple[Path, Path]:
    image_dir = tmp_path / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    colors = ["red", "green", "blue", "yellow", "purple", "orange", "cyan"]

    for i in range(count):
        product_id = str(1000 + i)
        filename = f"{product_id}.jpg"
        Image.new("RGB", (120, 180), colors[i % len(colors)]).save(image_dir / filename)
        rows.append(
            {
                "product_id": product_id,
                "product_name": f"Product {product_id}",
                "category": "Test",
                "image_path": filename,
            }
        )

    metadata_path = tmp_path / "metadata.csv"
    pd.DataFrame(rows).to_csv(metadata_path, index=False)
    return metadata_path, image_dir


def test_l2_normalize_unit_length_and_dtype():
    raw = np.array([[3.0, 4.0], [0.0, 0.0], [1.0, 2.0]], dtype=np.float64)
    normalized = l2_normalize(raw)

    assert normalized.dtype == np.float32
    assert np.allclose(np.linalg.norm(normalized[0]), 1.0, atol=1e-6)
    assert np.allclose(np.linalg.norm(normalized[1]), 0.0, atol=1e-6)
    assert np.allclose(np.linalg.norm(normalized[2]), 1.0, atol=1e-6)


def test_load_products_and_limit(tmp_path: Path):
    metadata_path, _ = _create_sample_dataset(tmp_path, count=5)

    all_df = load_products(metadata_path)
    assert len(all_df) == 5
    assert all_df["product_id"].tolist() == ["1000", "1001", "1002", "1003", "1004"]

    limited_df = load_products(metadata_path, limit=3)
    assert len(limited_df) == 3
    assert limited_df["product_id"].tolist() == ["1000", "1001", "1002"]


def test_load_products_rejects_missing_or_duplicate_ids(tmp_path: Path):
    bad_csv = tmp_path / "dup.csv"
    pd.DataFrame(
        [
            {"product_id": "1", "image_path": "1.jpg"},
            {"product_id": "1", "image_path": "2.jpg"},
        ]
    ).to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="duplicate"):
        load_products(bad_csv)

    missing_csv = tmp_path / "missing.csv"
    pd.DataFrame(
        [
            {"product_id": None, "image_path": "1.jpg"},
        ]
    ).to_csv(missing_csv, index=False)

    with pytest.raises(ValueError, match="missing"):
        load_products(missing_csv)


def test_resolve_image_path_blocks_traversal(tmp_path: Path):
    assert resolve_image_path(tmp_path, "3238.jpg") == tmp_path / "3238.jpg"

    for bad in ("../3238.jpg", "sub/3238.jpg", "sub\\3238.jpg", "/abs/3238.jpg", ""):
        with pytest.raises(ValueError):
            resolve_image_path(tmp_path, bad)


def test_validate_embeddings_checks_all_failure_modes():
    ids = ["a", "b"]
    valid = l2_normalize(np.ones((2, EMBEDDING_DIM), dtype=np.float32))
    stats = validate_embeddings(valid, ids)
    assert stats["num_embeddings"] == 2
    assert stats["embedding_dim"] == EMBEDDING_DIM
    assert stats["dtype"] == "float32"
    assert stats["nan_or_inf_vectors"] == 0
    assert stats["zero_norm_vectors"] == 0

    with pytest.raises(ValueError, match="dim"):
        validate_embeddings(valid[:, :10], ids)

    with pytest.raises(ValueError, match="float32"):
        validate_embeddings(valid.astype(np.float64), ids)

    with pytest.raises(ValueError, match="NaN/Inf"):
        bad = valid.copy()
        bad[0, 0] = np.nan
        validate_embeddings(bad, ids)

    with pytest.raises(ValueError, match="zero"):
        bad = valid.copy()
        bad[1] = 0.0
        validate_embeddings(bad, ids)

    with pytest.raises(ValueError, match="normalized"):
        validate_embeddings(valid * 2.0, ids)


def test_generate_embeddings_end_to_end_and_mapping(tmp_path: Path):
    metadata_path, image_dir = _create_sample_dataset(tmp_path, count=5)
    output_path = tmp_path / "trained" / "embeddings.npy"
    mapping_path = tmp_path / "trained" / "product_mapping.json"

    embeddings, product_ids, stats = generate_embeddings(
        metadata_path=metadata_path,
        image_dir=image_dir,
        output_path=output_path,
        mapping_path=mapping_path,
        batch_size=2,
        num_workers=0,
        extractor=DummyExtractor(),
    )

    assert embeddings.shape == (5, EMBEDDING_DIM)
    assert embeddings.dtype == np.float32
    assert product_ids == ["1000", "1001", "1002", "1003", "1004"]
    assert stats["max_norm_error"] < 1e-5

    loaded_emb = np.load(output_path)
    assert np.array_equal(loaded_emb, embeddings)

    with open(mapping_path, "r", encoding="utf-8") as file:
        mapping = json.load(file)

    assert len(mapping) == 5
    for idx, pid in enumerate(product_ids):
        assert mapping[str(idx)] == pid


def test_save_outputs_creates_aligned_mapping(tmp_path: Path):
    emb = l2_normalize(np.arange(2 * EMBEDDING_DIM, dtype=np.float32).reshape(2, EMBEDDING_DIM))
    ids = ["3238", "43044"]
    out = tmp_path / "emb.npy"
    mp = tmp_path / "map.json"

    save_outputs(emb, ids, output_path=out, mapping_path=mp)

    loaded_emb = np.load(out)
    loaded_map = json.loads(mp.read_text(encoding="utf-8"))
    assert loaded_emb.shape == (2, EMBEDDING_DIM)
    assert loaded_map == {"0": "3238", "1": "43044"}
