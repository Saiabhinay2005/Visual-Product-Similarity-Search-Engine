# ===== FEATURE EXTRACTION: ResNet50 -> one 2048-number vector per product =====
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import models, transforms

DATA = Path("prepared")  # in VS Code use Path("prepared")
BATCH = 64

# 1. Use the GPU if there is one
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using:", device)

# 2. Load ResNet50 pretrained on ImageNet and remove its last layer
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
model.fc = torch.nn.Identity()           # output = 2048 features, not 1000 classes
model.eval().to(device)

# 3. ImageNet input format
tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# 4. Products in the same order as metadata.csv / products.json
meta = pd.read_csv(DATA / "metadata.csv")
id_col = "id" if "id" in meta.columns else meta.columns[0]
ids = meta[id_col].astype(str).str.replace(".jpg", "", regex=False).tolist()
paths = [DATA / "images" / f"{i}.jpg" for i in ids]
print(len(paths), "images")

# 5. Run images through the model in batches (no training, weights frozen)
feats = []
with torch.no_grad():
    for s in range(0, len(paths), BATCH):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[s:s+BATCH]]).to(device)
        f = torch.nn.functional.normalize(model(x), dim=1)   # unit length for cosine search
        feats.append(f.cpu().numpy())
        if (s // BATCH) % 20 == 0:
            print(f"{min(s+BATCH, len(paths))}/{len(paths)}")

# 6. Save with NumPy
emb = np.concatenate(feats).astype("float32")
np.save(DATA / "embeddings.npy", emb)
(DATA / "embedding_ids.json").write_text(json.dumps(ids))
print("Saved", emb.shape)          # e.g. (10000, 2048)