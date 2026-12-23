import numpy as np


def l2_normalize(
    embeddings: np.ndarray,
    eps: float = 1e-12
) -> np.ndarray:
    """Apply L2 normalization row-wise to float32 embeddings."""

    emb = np.asarray(embeddings, dtype=np.float32)

    if emb.ndim != 2:
        raise ValueError(
            f"Expected 2D array for normalization, got shape {emb.shape}"
        )

    # Calculate the L2 norm of each embedding
    norms = np.linalg.norm(emb, axis=1, keepdims=True)

    # Normalize embeddings and prevent division by zero
    return (emb / np.maximum(norms, eps)).astype(
        np.float32, copy=False
    )