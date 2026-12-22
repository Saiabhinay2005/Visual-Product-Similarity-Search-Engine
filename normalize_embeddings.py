import numpy as np
from pathlib import Path

DATA = Path("prepared")

# 1. Load the vectors
emb = np.load(DATA / "embeddings.npy").astype("float32")

# 2. L2 normalization: divide each vector by its length
#    length = sqrt(x1² + x2² + ... + x2048²)
norms = np.linalg.norm(emb, axis=1, keepdims=True)
emb = emb / np.maximum(norms, 1e-12)      # 1e-12 avoids dividing by zero

# 3. Check: every vector should now have length 1.0
print("Lengths:", np.linalg.norm(emb, axis=1)[:5].round(4))

# 4. Save the normalized vectors
np.save(DATA / "embeddings.npy", emb)
print("Saved normalized embeddings:", emb.shape)