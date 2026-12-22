import numpy as np
from pathlib import Path


def l2_normalize(embeddings: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Apply L2 normalization row-wise to float32 embeddings."""
    emb = np.asarray(embeddings, dtype=np.float32)

    if emb.ndim != 2:
        raise ValueError(f"Expected 2D array for normalization, got shape {emb.shape}")

    # length = sqrt(x1^2 + x2^2 + ... + xD^2)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return (emb / np.maximum(norms, eps)).astype(np.float32, copy=False)


def main() -> None:
    data_dir = Path("prepared")
    embeddings_path = data_dir / "embeddings.npy"

    # 1. Load the vectors
    emb = np.load(embeddings_path).astype(np.float32)

    # 2. L2 normalization: divide each vector by its length
    emb = l2_normalize(emb)

    # 3. Check: every vector should now have length 1.0
    print("Lengths:", np.linalg.norm(emb, axis=1)[:5].round(4))

    # 4. Save the normalized vectors
    np.save(embeddings_path, emb)
    print("Saved normalized embeddings:", emb.shape)


if __name__ == "__main__":
    main()