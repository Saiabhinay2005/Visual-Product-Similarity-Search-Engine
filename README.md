# Visual Product Similarity Search Engine

Search a catalogue of **44,434 fashion products in 142 categories** using an image, text, or both. A FastAPI application serves the browser interface, local product images, and JSON endpoints. It can detect several products in an outfit and return up to five recommendations per product.

[Run locally](#run-locally) · [Search API](#search-api) · [Architecture](#architecture) · [Evaluation](#evaluation) · [Known limitations](#known-limitations) · [Full evaluation report](benchmark/duplicate_aware/REPORT.md)

## Search options

| Input | ResNet50 selected | CLIP selected |
|---|---|---|
| Image upload or public image URL | Image similarity with color reranking | Image embedding similarity |
| Text | Keyword matching on product name, category, and description | Semantic text-to-image retrieval |
| Image and text | Select CLIP for combined search | Equal-weight combination of normalized image and text embeddings |

- Use the same local image search for one product or a full outfit. The browser enables automatic detection for uploads, image URLs and combined queries. Each detected product group receives up to five matches. If detection finds nothing, the app searches the whole image.
- Filter by category, color, or gender. A manual category narrows the matching crops. If none qualifies, the app searches the whole image with that category.
- Both vector search engines remove repeated names and byte-identical photos within each result group. They keep the highest final score and fill available positions from the remaining eligible candidates. Keyword search deduplicates by name.
- Inspect boxes, crops, DINO confidence, CLIP verification cosine, and ranking details. ResNet50 image results also support Grad-CAM overlays.
- Compare models and switch between Flat and HNSW confusion matrices in **Model Comparison**.
- Local catalogue search is the default. Optional online search sends the query to SerpAPI and can consume credits. Keep the local source selected for offline testing.

## Run locally

The tested environment used Windows, Python 3.12.4, Git LFS, PyTorch, and CPU FAISS. Run the PowerShell commands from the root of a checkout that includes the application code and catalogue assets.

### 1. Install the environment

Install Python 3.12, Git and Git LFS. From the repository root, fetch the tracked binary files and install the Python packages.

```powershell
git lfs install
git lfs pull
git lfs ls-files
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Reuse an existing virtual environment if it already has the required packages. The six Git LFS objects total about 1.29 GiB. Each of `outputs/resnet50/` and `outputs/clip/` should contain `embeddings.npy`, `flat_index.faiss`, `hnsw_index.faiss`, and a matching `product_mapping.json`. The production application loads the saved indexes and mappings. The evaluation uses the saved embeddings. If the large files are still small text pointers, resolve Git LFS access before running either workflow.

### 2. Prepare the dataset and model weights

The catalogue comes from the [Fashion Product Text Images Dataset](https://www.kaggle.com/datasets/nirmalsankalana/fashion-product-text-images-dataset). The raw CSV in `data/data.csv` contains 44,441 records. Cleaning retained 44,434 unique product IDs in `outputs/metadata.csv`. Color and gender tags are extracted from product names and can be missing or inaccurate.

The raw image collection is excluded from Git. Place the original files directly under `data/images/` or `data/data/`, with filenames matching the metadata's `image_path` column. The app uses the first existing directory in that order. If neither exists, it asks KaggleHub for the cached or downloaded dataset. Avoid leaving an empty image directory that shadows the correct one.

Startup loads torchvision ResNet50 with ImageNet V2 weights and Transformers `openai/clip-vit-base-patch32`. The first detection request loads `IDEA-Research/grounding-dino-tiny`. A first run can require network access for missing weights or data. For offline use, cache the weights and supply the original images locally. Local product retrieval requires no SerpAPI key. If using online search, configure `SERPAPI_API_KEY` privately in the environment or the ignored root `.env` file.

### 3. Start the application

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [the application](http://127.0.0.1:8000/) or the [interactive API documentation](http://127.0.0.1:8000/docs). The initial local selection is ResNet50 with HNSW. Choose CLIP for semantic text or combined queries. The saved catalogue assets are sufficient to run search once the photos and model weights are available. No training or index build is required.

## Search API

The POST endpoints accept form fields. Send at most one image source, either `file` or `image_url`. Supported image formats are JPEG, PNG, and WebP, with limits of 10 MiB and 25 million pixels.

| Endpoint | Purpose |
|---|---|
| `POST /api/search` | Search with `file`, `image_url`, or `text`. Options include `model`, `mode`, `category`, `color`, `gender`, `source`, and `auto_detect`. |
| `POST /api/detect` | Return detected objects, boxes, and crop previews for an image. |
| `POST /api/explain` | Generate a ResNet50 Grad-CAM overlay from a query image and `product_id`. An optional crop requires all four coordinates `x1`, `y1`, `x2`, and `y2`. |
| `GET /products/{product_id}` | Serve a local catalogue image. |

Run these local examples in a second PowerShell terminal. The upload uses the sample outfit in the repository root.

```powershell
curl.exe -sS -F "source=local" -F "model=clip" -F "text=brown leather belt" http://127.0.0.1:8000/api/search
curl.exe -sS -F "source=local" -F "model=resnet50" -F "file=@test_image.jpg" http://127.0.0.1:8000/api/search
curl.exe -sS -F "source=local" -F "model=clip" -F "file=@cropped_test.jpg" -F "text=dark sunglasses" -F "auto_detect=false" http://127.0.0.1:8000/api/search
```

The last request uses the API-only `auto_detect=false` option to search the entire image directly. For automatic searches, read `objects[].results` for per-group matches. The response also includes `search_scope`, `total_objects` and `total_results`.

## Architecture

1. **Input and detection.** FastAPI validates the query. Grounding DINO proposes objects, and the detector groups likely shoe pairs and adjusts heavily occluded garment crops. CLIP verifies the labels. Hat-only proposals require independent CLIP agreement. CLIP can correct a proposed region to `scarf` without adding scarf to the DINO prompt.
2. **Feature extraction.** The app reuses model instances and batches compatible crops. Selected tall, ambiguous shirt and jacket crops receive aspect-ratio-preserving padding for verification. The app reuses CLIP features only when retrieval uses the same input. ResNet50 produces 2,048-dimensional vectors and CLIP produces 512-dimensional vectors.
3. **Retrieval.** FAISS uses inner products on L2-normalized vectors. Unrestricted queries can use exact Flat or approximate HNSW, with a Flat fallback if needed. Category, color, and gender filters use exact search over eligible vectors. Detected categories often activate this path. Compare `requested_mode` with `mode` in the response.
4. **Ranking and duplicate removal.** ResNet50 applies a 0.5 cosine cutoff and, when color is available, scores candidates with 80% cosine similarity and 20% CIELAB-based color similarity. CLIP ranks by cosine similarity. Both engines check normalized names and cached SHA-256 file digests in final score order. The digest cache uses the photo path and modification time.

| Path | Contents |
|---|---|
| `app.py`, `config.py` | API routes, application lifecycle, model settings, and category mapping |
| `templates/`, `static/` | Jinja templates, JavaScript, and CSS |
| `data/`, `preprocessing/` | Source metadata, local photos, input validation, preprocessing, and detection |
| `feature_extraction/`, `indexing/` | Encoders, embedding utilities, and FAISS index management |
| `retrieval/` | ResNet50, CLIP, keyword and online search, and Grad-CAM in `explainability.py` |
| `outputs/` | Production catalogue, split IDs, product mappings, embeddings, and indexes |
| `evaluation/`, `benchmark/` | Split handling, metric calculations, historical results, and duplicate-aware results |
| `tests/`, `Docs/` | Regression tests, project notes, and reference material |

## Evaluation

The [duplicate-aware report](benchmark/duplicate_aware/REPORT.md) covers the full benchmark, product-level examples, browser checks, and an independent visual review procedure. The original split had 35,546 gallery items and 8,888 test items. **233 test images had byte-identical copies in the gallery**, even though their product IDs differed.

The evaluator keeps one representative per identical photo, prefers the gallery, and excludes photos with conflicting category or color labels. It uses **34,972 gallery photos and 8,638 test queries** for both models. It builds temporary gallery-only indexes from existing embeddings. The original split IDs and production indexes stay intact.

### Unrestricted vector search

| Model | Index | Top-1 category | Precision@5 | Recall@5 | ANN recall@5 | Color agreement | Mean / P95 search (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| ResNet50 | Flat | 85.01% | 80.76% | 1.07% | Reference | 35.42% | 24.758 / 32.374 |
| ResNet50 | HNSW | 84.94% | 80.74% | 1.07% | 99.91% | 35.41% | 0.630 / 0.954 |
| CLIP | Flat | 86.83% | 82.85% | 1.09% | Reference | 44.52% | 2.252 / 2.901 |
| CLIP | HNSW | 86.85% | 82.85% | 1.09% | 99.86% | 44.54% | 0.344 / 0.477 |

**Category accuracy measures agreement with a catalogue label.** A red handbag retrieved for a black handbag can count as a correct category match despite a poor visual match. Precision@5 counts same-category results among five neighbors. Recall@5 divides that count by all gallery items in the query category, which can number in the thousands. ANN recall measures overlap with Flat's five exact neighbor IDs. Color agreement compares pairs with two known metadata color labels.

CLIP led on these category and color measures. Shape, material, pattern, and perceived similarity require separate review. The benchmark excludes production category filters, detection, color reranking, and application overhead.

- Current metrics and confusion matrices are under [ResNet50](benchmark/duplicate_aware/resnet50/evaluation/) and [CLIP](benchmark/duplicate_aware/clip/evaluation/).
- Historical [ResNet50](benchmark/resnet50/evaluation/) and [CLIP](benchmark/clip/evaluation/) results use the earlier split. The query populations differ.

### Previously measured end-to-end performance

On an Intel Core i7-1165G7, warm automatic search averaged **9.18 s for ResNet50** and **9.07 s for CLIP** across 17 images per model. Direct unfiltered HNSW requests averaged **176 ms** and **137 ms** respectively across 12 catalogue images per model. These local API measurements include serialization and exclude network transit, process startup, and browser rendering. The workloads differ. Detection dominates the automatic path and CPU load affects timings.

These measurements come from the linked evaluation report and predate the latest crop, verification and duplicate-removal changes. The Model Comparison page reads the saved metrics and confusion matrices directly.

## Known limitations

- Reflections can appear as separate product groups. Similar overlapping shoes can merge incorrectly, and occluded pairs can split. The detector can miss skirts in full outfits or produce duplicate regions for a single item.
- CLIP can return weak matches where ResNet50 returns an empty group. A high similarity score does not guarantee a match in color, shape or pattern. The catalogue has limited coverage of some styles, including red floral shirts.
- SHA-256 detects identical files. Re-encoded photographs and visually similar variants can still appear together. Deduplication runs independently for each product group.
- Independent box annotations and human relevance ratings were unavailable. Detection precision, localization accuracy and subjective visual relevance remain unmeasured.

## Tests and benchmark commands

The last full validation passed **111 regression tests**. Run the suite from the repository root, scoped to `tests/` so pytest collects only automated tests.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
```

To reproduce the duplicate-aware benchmark, point both commands at the same local catalogue directory. These commands **overwrite the corresponding results under `benchmark/duplicate_aware/`**. Use a separate checkout to retain the published run unchanged.

```powershell
$images = '.\data\images'
.\.venv\Scripts\python.exe -m evaluation.evaluation --model resnet50 --image-dir $images
.\.venv\Scripts\python.exe -m evaluation.evaluation --model clip --image-dir $images
```
