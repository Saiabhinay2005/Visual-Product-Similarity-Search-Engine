"""
build_index.py - adds all vectors to a FAISS index and saves it to disk
Run:  python build_index.py --type flat     (exact search, start here)
      python build_index.py --type ivf      (faster, clusters the vectors)
      python build_index.py --type hnsw     (fast graph search, your locked stack)
"""
import argparse, time
from pathlib import Path
import numpy as np
import faiss

ap = argparse.ArgumentParser()
ap.add_argument("--type", default="flat", choices=["flat", "ivf", "hnsw"])
args = ap.parse_args()
DATA = Path("prepared")

# 1. Load the normalized vectors
emb = np.load(DATA / "embeddings.npy").astype("float32")
faiss.normalize_L2(emb)                  # safety: length 1, so IP = cosine
n, d = emb.shape                          # e.g. 10000, 2048
print("Vectors:", emb.shape)

# 2. Create the index
if args.type == "flat":
    # Compares the query with EVERY vector. 100% accurate, slower for huge data.
    index = faiss.IndexFlatIP(d)

elif args.type == "ivf":
    # Groups vectors into nlist clusters and only searches the closest few.
    nlist = int(4 * np.sqrt(n))           # ~400 clusters for 10k products
    quantizer = faiss.IndexFlatIP(d)
    index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
    index.train(emb)                      # IVF must learn the clusters first
    index.nprobe = 10                     # clusters checked per search

else:
    # Builds a graph linking each vector to its 32 nearest neighbours.
    index = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 200
    index.hnsw.efSearch = 64

# 3. Add all vectors (vector i = product i in products.json)
t = time.time()
index.add(emb)
print(f"Added {index.ntotal} vectors in {time.time()-t:.1f}s")

# 4. Save to disk
out = DATA / f"products_{args.type}.index"
faiss.write_index(index, str(out))
print("Saved", out)

# 5. Test: product 0 should find itself first with a score near 1.0
t = time.time()
scores, ids = index.search(emb[:1], 5)
print(f"Top 5 for product 0: {ids[0]} {scores[0].round(3)}  ({(time.time()-t)*1000:.2f} ms)")