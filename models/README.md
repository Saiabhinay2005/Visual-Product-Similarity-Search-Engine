# Pretrained models

The backend loads pretrained models through torchvision and Hugging Face Transformers. This directory documents those models. The application uses the libraries' caches and does not look for weights in this folder.

| Model and source | Purpose | Loading time |
|---|---|---|
| ResNet50 with torchvision `ResNet50_Weights.IMAGENET1K_V2` ([ImageNet weights](https://download.pytorch.org/models/resnet50-11ad3fa6.pth)) | The classifier is replaced with an identity layer to produce 2,048-dimensional image features. ResNet50 also supports Grad-CAM explanations. | FastAPI startup |
| [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) | `openai/clip-vit-base-patch32` encodes images and text into a shared 512-dimensional space for image, semantic text and combined search. The detector reuses the CLIP encoder for category verification. | FastAPI startup |
| [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) | `IDEA-Research/grounding-dino-tiny` proposes product bounding boxes, labels and confidence scores for the detection pipeline. | First request that requires detection |

## First run and caching

1. Install the [backend dependencies](../backend/requirements.txt) and configure the local database and catalogue. From the repository root, start FastAPI with the project's virtual environment.

   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app:app --app-dir backend --host 127.0.0.1 --port 8000
   ```

2. Allow internet access for any missing pretrained weights, model configurations, processors and tokenizer files. After signing in, run a **Local Catalogue** image search with [the sample outfit](../tests/sample_images/test_image.jpg) to load Grounding DINO as well. Starting the backend alone does not populate the detector cache.
3. Subsequent starts reuse cached files. The usual Windows locations are `%USERPROFILE%\.cache\torch\hub\checkpoints` for torchvision and `%USERPROFILE%\.cache\huggingface\hub` for Hugging Face. Library settings such as `TORCH_HOME`, `HF_HOME` and `HF_HUB_CACHE` can change these locations. For offline use, prepare both caches under the account running the backend and make the catalogue photos available locally. Hugging Face may check for updates unless offline mode is enabled.

The [feature extractor](../backend/feature_extraction/feature_extractor.py) selects the encoders and weights. [Configuration](../backend/config.py) specifies the detector ID, and [object detection](../backend/preprocessing/object_detection.py) loads its model and processor. The [FastAPI application](../backend/app.py) manages their lifetime.

## Weights, embeddings and indexes

Pretrained weights are the learned parameters used to process new queries. Catalogue embeddings are the saved, L2-normalized feature vectors generated from product images. The FAISS indexes search those vectors, and the product mappings associate vector positions with catalogue IDs.

Keep each model's `embeddings.npy`, `flat_index.faiss`, `hnsw_index.faiss` and `product_mapping.json` together under `outputs/resnet50/` or `outputs/clip/`. The application loads the existing indexes and mappings. The evaluation uses the saved embeddings. Fetching missing pretrained weights does not require retraining, regenerating embeddings or rebuilding indexes.
