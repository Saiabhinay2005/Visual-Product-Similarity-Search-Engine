# VisualFind: Visual Product Similarity Search Engine

VisualFind searches **44,434 fashion products across 142 categories** using an image, a description or both. Upload an outfit to get separate recommendations for individual products, or describe a product to search the catalogue without a photo.

[Windows setup](#first-time-windows-setup) · [Daily startup](#daily-startup) · [Usage](#usage) · [API](#api) · [Evaluation](#evaluation) · [Testing](#testing) · [Team](#team-contributions)

> **Version guide**
>
> `refactor/project-structure` is the verification branch for the authenticated React application, based on `feature/auth-integration` (commit `4f054f5`). It uses PostgreSQL and requires login for search. The earlier `feature/version-2` (commit `57c8064`) serves the Jinja dashboard without login and uses the old directory layout.

## Problem and objectives

A shopper may recognize a product without knowing its catalogue name. A full outfit also contains several items, so a single whole-image match can return the wrong product. VisualFind aims to:

- Identify individual products and retrieve up to five matches for each.
- Combine visual and textual evidence while respecting catalogue filters.
- Explain recommendations and compare retrieval quality and latency on a consistent test set.

## Features

Register, log in and log out through the React interface. The app restores the session on refresh and redirects unauthenticated users to login. Password recovery pages and API routes exist, but live email delivery and the complete reset flow remain unverified.

| Input | ResNet50 selected | CLIP selected |
|---|---|---|
| Image upload or public image URL | Image similarity with color reranking | Image embedding similarity |
| Text | Keyword matching on product name, category, and description | Semantic text-to-image retrieval |
| Image and text | Dashboard switches to CLIP | Equal-weight combination of normalized image and text embeddings |

- Use the same local image search for one product or a full outfit. The browser enables automatic detection for uploads, image URLs and combined queries. Each detected product group receives up to five matches. If detection finds nothing, the app searches the whole image.
- Filter by category, color, or gender. A manual category narrows the matching crops. If none qualifies, the app searches the whole image with that category.
- Both vector search engines remove repeated names and byte-identical photos within each result group. They keep the highest final score and fill available positions from the remaining eligible candidates. Keyword search deduplicates by name.
- Inspect boxes, crops, DINO confidence, CLIP verification cosine, and ranking details. ResNet50 image results also support Grad-CAM overlays.
- Compare models and switch between Flat and HNSW confusion matrices in **Model Comparison**.
- Local catalogue search is the default. Optional online search sends the query to SerpAPI and can consume credits. Keep the local source selected for offline testing.

The dashboard includes searchable categories, upload and URL previews, a reset button, group-specific product details and an About page. Online results can include an image, store, price and external product link. The online path sends one query to the provider per search, without expanding it into per-object requests.

## System architecture

```mermaid
flowchart LR
    UI["React dashboard"] -->|Credentialed HTTP| API["FastAPI"]
    Legacy["Jinja dashboard"] --> API
    API --> Auth["JWT and SQLAlchemy"]
    Auth --> DB[("PostgreSQL")]
    API --> Search["Local search"]
    Search --> Vision["Grounding DINO, CLIP and ResNet50"]
    Search --> Catalog["Catalogue images and metadata"]
    Search --> Index["FAISS indexes and product mappings"]
    API --> Reports["Saved metrics and confusion matrices"]
    API -->|Online queries only| Provider["SerpAPI"]
```

PostgreSQL stores accounts and password reset records. The application reads catalogue files, model assets and saved evaluation results separately. FastAPI loads the retrieval engines once per process and initializes the detector on demand.

### User workflow

```mermaid
flowchart TD
    Open["Open VisualFind"] --> Session{"Active session?"}
    Session -->|No| Login["Register if needed, then log in"]
    Login --> Home["Dashboard"]
    Session -->|Yes| Home
    Home --> Source{"Search source"}
    Source -->|Local| Local["Choose input, model and optional filters"]
    Source -->|Online| Online["Submit one image, text or combined query"]
    Local --> Results["Review results and match explanations"]
    Online --> Links["Review stores, prices and product links"]
    Home --> Compare["View model comparison or project information"]
```

### Local image search

```mermaid
flowchart TD
    Input["Validate and decode upload or public URL"] --> Detect{"Automatic detection?"}
    Detect -->|Yes| Boxes["Grounding DINO proposals"]
    Boxes --> Verify["CLIP verification, crop checks and shoe grouping"]
    Verify --> Match{"Compatible product groups?"}
    Match -->|Yes| Crops["One query per group"]
    Match -->|No| Whole["Whole-image query"]
    Detect -->|No| Whole
    Crops --> Encode["ResNet50 or CLIP features"]
    Whole --> Encode
    Encode --> Text["Combine with CLIP text features if supplied"]
    Text --> Filter{"Category, color or gender restrictions?"}
    Filter -->|Yes| Exact["Exact search over eligible vectors"]
    Filter -->|No| All["Flat or HNSW search"]
    Exact --> Rank["Score, rank and remove duplicates"]
    All --> Rank
    Rank --> Return["Return up to five matches per query"]
```

The browser enables detection for local image queries. Hat-only proposals need independent CLIP agreement. CLIP can also correct a proposed garment to a scarf. Compatible crops are batched and CLIP features are reused when the prepared inputs match. Text-only requests skip detection.

## Technology stack

| Technology | Role |
|---|---|
| React 19, React Router, Axios, Vite, Tailwind CSS | Dashboard, protected routes, credentialed requests, development server and styling |
| Python 3.12, FastAPI, Uvicorn, Pydantic, Jinja2 | Request validation, HTTP API and retained HTML dashboard |
| PostgreSQL 16, Docker, SQLAlchemy, psycopg2, Alembic | Local database container, ORM, database driver and migrations |
| PyJWT, pwdlib with Argon2, python-dotenv | Session tokens, password hashing and backend configuration |
| Pillow, pandas, NumPy, KaggleHub | Image processing, metadata, vector operations and dataset access |
| PyTorch, torchvision, Transformers | Pretrained ResNet50, CLIP and Grounding DINO inference |
| FAISS CPU, Git LFS | Vector retrieval and distribution of large generated files |
| SerpAPI, SMTP | Optional external product search and password recovery email |
| pytest, HTTPX, scikit-learn, Matplotlib | Regression and API tests, evaluation and saved visualizations |

## Dataset and retrieval

The catalogue comes from the [Fashion Product Text Images Dataset](https://www.kaggle.com/datasets/nirmalsankalana/fashion-product-text-images-dataset). The raw CSV in `data/data.csv` contains 44,441 records. Cleaning retained 44,434 unique product IDs in `outputs/metadata.csv`. Color and gender tags are extracted from product names and can be missing or inaccurate.

- **ResNet50** uses torchvision ImageNet V2 weights. `preprocessing/preprocess.py` applies EXIF orientation, RGB conversion, white compositing for transparency, aspect-ratio-preserving resize and white padding to 224 × 224, then ImageNet normalization. Output dimension is **2,048**.
- **CLIP** uses `openai/clip-vit-base-patch32` and its image/text processor. Both encoders produce **512-dimensional** vectors. Selected crops receive aspect-ratio-preserving preparation before CLIP processing.
- **Grounding DINO** uses `IDEA-Research/grounding-dino-tiny`. Its detection confidence and CLIP verification cosine are separate scores.
- **FAISS** uses inner product on L2-normalized vectors. `IndexFlatIP` is exact. `IndexHNSWFlat` uses `M=32`, `efConstruction=200` and `efSearch=64`. Unrestricted HNSW can fall back to Flat. Category, color or gender restrictions use exact similarity over eligible vectors. Detected categories often trigger this path.
- **Ranking** applies a 0.5 cosine cutoff for ResNet50 and uses 80% cosine plus 20% CIELAB-based color similarity when color is available. CLIP ranks by cosine similarity. Both vector engines check normalized names and cached SHA-256 photo digests in final score order. Cache entries depend on file path and modification time.

See the [model guide](models/README.md) for pretrained weight sources and cache locations.

### Offline catalogue preparation

These steps describe how the existing assets were produced. **Skip them for normal installation.** Rebuilding can overwrite the published assets.

1. [Dataset preparation](backend/preprocessing/dataset.py) validates filenames and image contents, removes invalid records and duplicate filenames or IDs, and writes cleaned metadata. Seven records were removed for missing or blank metadata. See [Onkar’s original dataset report](docs/Onkar_Dataset_Management.md).
2. [Embedding generation](backend/feature_extraction/embeddings.py) encodes the photos in metadata order, L2-normalizes the vectors and saves `embeddings.npy` and `product_mapping.json` for each encoder.
3. [Index management](backend/indexing/index_manager.py) builds the model-specific `flat_index.faiss` and `hnsw_index.faiss` files. The mappings connect vector positions to product IDs. Keep the files for each model together.
4. [Evaluation](backend/evaluation/evaluation.py) uses the saved embeddings and separate gallery and test IDs. Its temporary gallery indexes leave production search unchanged.

## Repository layout

| Path | Responsibility |
|---|---|
| [frontend/](frontend/) | React application, account pages, API client, dashboard components and Vite configuration |
| [backend/](backend/) | `app.py`, `config.py`, `requirements.txt`, SMTP and reset helpers |
| `backend/auth/`, `backend/database/`, `backend/alembic/` | Authentication, database sessions, ORM models and versioned migrations |
| `backend/preprocessing/`, `backend/feature_extraction/` | Input validation, detection, cropping and encoders |
| `backend/indexing/`, `backend/retrieval/`, `backend/evaluation/` | FAISS, ranking, keyword and online search, Grad-CAM and evaluation |
| `backend/templates/`, `backend/static/` | Jinja dashboard, JavaScript and the original CSS shared with React |
| [data/](data/) | Source metadata and optional local catalogue photos |
| [models/](models/README.md) | Pretrained model loading instructions |
| [outputs/](outputs/) | Cleaned metadata, split IDs, product mappings, embeddings and indexes |
| [benchmark/](benchmark/) | Historical and duplicate-aware evaluation results |
| [tests/](tests/) | Automated tests, import setup and [sample images](tests/sample_images/) |
| [docs/](docs/) | Dataset notes, [presentations](docs/Presentations/) and [research papers](docs/Research%20Papers/) |
| `.env.example`, `.gitignore`, `.gitattributes` | Configuration template, local exclusions and Git LFS rules |

## First-time Windows setup

Use PowerShell. Install [Git for Windows](https://gitforwindows.org/), [Git LFS](https://git-lfs.com/), [Python 3.12](https://www.python.org/downloads/windows/) with the Windows launcher, [Node.js 22](https://nodejs.org/en/download) with npm and [Docker Desktop](https://www.docker.com/products/docker-desktop/). Start Docker Desktop in Linux container mode. Docker runs PostgreSQL only. Python and Node run on Windows.

### 1. Get the verification branch

The commands below require the restructured files to be committed and published. If the branch is unavailable on GitHub, obtain the complete verification checkout from the team. A clone cannot include uncommitted moves. **After the merge to `main`, replace `--branch refactor/project-structure` with `--branch main` in the clone command.**

```powershell
git --version
git lfs install
py -3.12 --version
node --version
npm.cmd --version
docker version

git clone --branch refactor/project-structure https://github.com/Saiabhinay2005/Visual-Product-Similarity-Search-Engine.git
Set-Location Visual-Product-Similarity-Search-Engine
git branch --show-current
git lfs pull
git lfs ls-files
Get-Item .\backend\app.py, .\backend\alembic.ini, .\frontend\package-lock.json, .\.env.example
```

Run the remaining commands from the repository root. Git LFS retrieves six generated files (about 1.29 GiB) across `outputs/resnet50/` and `outputs/clip/`. Each directory contains one embedding array and two indexes, plus a mapping tracked by ordinary Git. If the binary files are still small text pointers, resolve LFS access before starting the backend.

### 2. Install the backend and frontend

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\backend\requirements.txt
.\.venv\Scripts\python.exe -m pip check
npm.cmd --prefix frontend ci
```

The commands use the virtual environment directly, so PowerShell activation is optional.

### 3. Prepare catalogue images and pretrained weights

The raw image collection is excluded from Git. Place the original files directly under `data/images/` or `data/data/`, with filenames matching the metadata's `image_path` column. The app uses the first existing directory in that order. If neither exists, it asks KaggleHub for the cached or downloaded dataset. Avoid leaving an empty image directory that shadows the correct one.

The first startup loads ResNet50 and CLIP. The first automatic image search loads Grounding DINO. Allow network access for any missing dataset or pretrained weights, or prepopulate the local caches. Training, embedding generation and index rebuilding are unnecessary for this setup.

Git LFS supplies neither the photos nor the pretrained weights. See [models/README.md](models/README.md) for first-run and offline instructions.

### 4. Configure the root environment

Create the private `.env` beside the root README from [the template](.env.example). The guard preserves an existing installation.

```powershell
if (-not (Test-Path -LiteralPath .\.env)) {
    Copy-Item -LiteralPath .\.env.example -Destination .\.env
}
notepad.exe .\.env
```

- Set `DATABASE_URL` to `postgresql+psycopg2://visualfind:REPLACE_DB_PASSWORD@127.0.0.1:5432/visualfind` for the example container below. Choose a private password and URL-encode any reserved characters in the URL.
- Set `JWT_SECRET_KEY` to an independent, randomly generated secret. Use a password manager to generate and store both values. Keep `JWT_ALGORITHM=HS256` and `ACCESS_TOKEN_EXPIRE_MINUTES=30` for the default local setup. The cookie has a 30-minute maximum age.
- Leave `SERPAPI_API_KEY` empty for catalogue-only search. Configure the template's `MAIL_*` settings only for SMTP recovery. Leave the optional CPU overrides commented out unless you need explicit thread limits.

Save and close the file. Keep secrets out of Git, screenshots and frontend variables.

### 5. Create PostgreSQL and apply migrations

For a fresh database, enter the same database password in its original, unencoded form when prompted. Docker receives it through the PowerShell process environment. The named volume persists data across container restarts.

```powershell
$password = Read-Host "PostgreSQL password" -AsSecureString
$env:POSTGRES_PASSWORD = [System.Net.NetworkCredential]::new("", $password).Password
try {
    docker run --name visualfind-postgres `
        -e POSTGRES_USER=visualfind -e POSTGRES_DB=visualfind -e POSTGRES_PASSWORD `
        -p 127.0.0.1:5432:5432 -v visualfind-pgdata:/var/lib/postgresql/data `
        -d postgres:16
} finally {
    Remove-Item Env:POSTGRES_PASSWORD
    Remove-Variable password
}
docker exec visualfind-postgres pg_isready -U visualfind -d visualfind
```

Repeat the readiness check until PostgreSQL accepts connections. For an existing container, skip creation and use its original credentials. Editing `.env` alone does not change an initialized database password.

```powershell
.\.venv\Scripts\python.exe -m alembic -c .\backend\alembic.ini upgrade head
.\.venv\Scripts\python.exe -m alembic -c .\backend\alembic.ini current
```

Revision `d0557d887adc` creates `users` and `31450074dea4` adds `password_reset_tokens`. Apply `upgrade head` again when new migrations arrive. For the first launch, continue directly to the two terminals below.

## Daily startup

Start Docker Desktop. If PostgreSQL is stopped, run the following commands with your database role and database name.

```powershell
docker start visualfind-postgres
docker exec visualfind-postgres pg_isready -U visualfind -d visualfind
```

Open two PowerShell terminals in the repository root.

**Terminal 1 — FastAPI**

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --app-dir backend --host 127.0.0.1 --port 8000
```

**Terminal 2 — React**

```powershell
npm.cmd --prefix frontend run dev -- --host localhost --port 5173 --strictPort
```

Open [VisualFind](http://localhost:5173/). The [authenticated Jinja dashboard](http://localhost:8000/) and [FastAPI docs](http://localhost:8000/docs) share the backend port. Use `localhost` consistently in the browser. CORS allows `http://localhost:5173` and Axios sends credentials to `http://localhost:8000`. An unauthenticated `GET /api/search-options` should return 401. A 404 can indicate an older backend on port 8000.

## Usage

1. [Register](http://localhost:5173/register) and [log in](http://localhost:5173/login). On refresh, React checks `/api/auth/me` to restore the session.
2. Leave **Local Catalogue**, **ResNet50** and **HNSW** selected. Upload [tests/sample_images/test_image.jpg](tests/sample_images/test_image.jpg) to try outfit detection or [tests/sample_images/cropped_test.jpg](tests/sample_images/cropped_test.jpg) for a cropped product.
3. Select **Search Similar Products**. Inspect the boxes, crop previews and actual search index. Expand **Why this match?** or use **Show Grad-CAM** on a ResNet50 image result. Select a product image for details.
4. Try **Text** with `brown leather belt` under both models. **Image + Text** selects CLIP automatically. **Reset** clears the query and filters.
5. Open **Model Comparison** for the saved metrics and four confusion matrices. Use the profile menu to log out.

## API

### Authentication

Send JSON to `/api/auth` routes and retain the login cookie for subsequent requests. Registration requires a 2–100 character name, a valid email address and an 8–128 character password.

| Method and path | Request or purpose |
|---|---|
| `POST /api/auth/register` | `full_name`, `email`, `password` |
| `POST /api/auth/login` | `email`, `password`. Sets the HTTP-only session cookie. |
| `GET /api/auth/me` | Return the user associated with the session. |
| `POST /api/auth/logout` | Clear the session cookie. |
| `POST /api/auth/forgot-password` | `email`. Requests a reset link using the configured SMTP service. |
| `POST /api/auth/reset-password` | `token`, `new_password`, `confirm_password` |

### Search and supporting routes

The dashboard, options, search, detection and explanation routes require a valid session. Search POSTs use form fields and support multipart uploads. Supply at most one image source. Images must be JPEG, PNG or WebP, at most 10 MiB and 25 million pixels. URLs must be public HTTP or HTTPS addresses.

| Method and path | Purpose |
|---|---|
| `GET /api/search-options` | Categories, colors, genders and saved model comparison data |
| `POST /api/search` | Search with `file`, `image_url` or `text`. Parameters are `model` (`resnet50` or `clip`), `mode` (`flat` or `hnsw`), `category`, `color`, `gender`, `source` (`local` or `online`) and `auto_detect` (default `true`). |
| `POST /api/detect` | Return detected objects, boxes and crop previews for `file` or `image_url`. |
| `POST /api/explain` | ResNet50 Grad-CAM for `product_id` and the original image source. Supply all of `x1`, `y1`, `x2` and `y2` for a crop. |
| `GET /`, `POST /search` | Authenticated Jinja dashboard and HTML form submission |
| `GET /products/{product_id}` | Local catalogue photo |
| `GET /static/matrices/{model}_{mode}.png` | Saved confusion matrix, for example `/static/matrices/clip_flat.png` |

Read `objects[].results` for grouped recommendations and `results` for flat searches. The response includes `search_scope`, `total_objects`, `total_results`, `response_seconds`, `requested_mode` and actual `mode`. The latter can be `flat`, `hnsw`, `mixed` or null when no vector mode applies. The API-only `auto_detect=false` option searches a whole image directly.

To try a local request, log in through React, open the API documentation in the same browser and use **Try it out** on `POST /api/search`. For semantic search, set `source=local`, `model=clip` and `text=brown leather belt`. For combined search, add an upload and keep CLIP selected.

## Evaluation

The [duplicate-aware report](benchmark/duplicate_aware/REPORT.md) covers the full benchmark, product-level examples, browser checks, and an independent visual review procedure. The original split had 35,546 gallery items and 8,888 test items. **233 test images had byte-identical copies in the gallery**, even though their product IDs differed.

The original seed-42 split was stratified within categories and kept singletons in the gallery. The evaluator keeps one representative per identical photo, prefers the gallery, and excludes photos with conflicting category or color labels. It uses **34,972 gallery photos and 8,638 test queries** for both models. It builds temporary gallery-only indexes from existing embeddings. The original split IDs and production indexes stay intact.

### Unrestricted vector search

The evaluation covered 136 of 142 categories as queries. After one warmup per index, each saved query vector was searched with Flat and then HNSW. Times below cover vector search and lightweight result capture only.

| Model | Index | Top-1 category | Precision@5 | Recall@5 | ANN recall@5 | Color agreement | Mean / P95 search (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| ResNet50 | Flat | 85.01% | 80.76% | 1.07% | Reference | 35.42% | 24.7577 / 32.3741 |
| ResNet50 | HNSW | 84.94% | 80.74% | 1.07% | 99.91% | 35.41% | 0.6304 / 0.9538 |
| CLIP | Flat | 86.83% | 82.85% | 1.09% | Reference | 44.52% | 2.2522 / 2.9010 |
| CLIP | HNSW | 86.85% | 82.85% | 1.09% | 99.86% | 44.54% | 0.3444 / 0.4772 |

**Category accuracy measures agreement with a catalogue label.** A red handbag retrieved for a black handbag can count as a correct category match despite a poor visual match. Precision@5 counts same-category results among five neighbors. Recall@5 divides that count by all gallery items in the query category, which can number in the thousands. ANN recall measures overlap with Flat's five exact neighbor IDs. Color agreement compares pairs with two known metadata color labels.

CLIP led on these category and color measures. Shape, material, pattern, and perceived similarity require separate review. The benchmark excludes production category filters, detection, color reranking, and application overhead.

- Current metrics and confusion matrices are under [ResNet50](benchmark/duplicate_aware/resnet50/evaluation/) and [CLIP](benchmark/duplicate_aware/clip/evaluation/).
- Historical [ResNet50](benchmark/resnet50/evaluation/) and [CLIP](benchmark/clip/evaluation/) results use the earlier split. The query populations differ.

Full catalogue index sizes shown in the dashboard are 347.14 MiB (ResNet50 Flat), 358.68 MiB (ResNet50 HNSW), 86.79 MiB (CLIP Flat) and 98.32 MiB (CLIP HNSW). These sizes refer to the production indexes, separate from the temporary evaluation gallery.

### Historical end-to-end API measurements

On an Intel Core i7-1165G7, the [evaluation report](benchmark/duplicate_aware/REPORT.md) recorded the following warm requests. Timings include backend processing and response serialization. They exclude process startup, network transit and browser rendering.

| API workload per model | ResNet50 mean / P95 | CLIP mean / P95 |
|---|---:|---:|
| Automatic detection, 17 images | 9.179 / 10.284 s | 9.074 / 10.239 s |
| Direct whole-image HNSW, 12 unfiltered catalogue images | 175.56 / 278.79 ms | 136.92 / 148.63 ms |

Detection dominated the automatic path. **The three-second end-to-end target was not achieved for automatic multi-object search on this CPU.** The fast direct requests bypass detection and use a different workload. These historical measurements predate later crop, verification, duplicate-removal and authentication changes.

## Testing

Run from the repository root. The test configuration adds `backend/` to the Python import path.

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
npm.cmd --prefix frontend run build
Push-Location frontend
.\node_modules\.bin\eslint.cmd src/App.jsx src/components/Navbar.jsx src/components/Sidebar.jsx src/pages/Home.jsx src/pages/ModelComparison.jsx src/pages/About.jsx
Pop-Location
```

**Recorded results**

- After backend relocation, **127 tests passed** and the React production build succeeded. FastAPI startup loaded both 44,434-product mappings and all four indexes. Alembic reported the existing database at head.
- Automated authentication tests use SQLite. Earlier live integration checks used PostgreSQL, React and FastAPI on a temporary backend port. They covered login, session persistence and expiry, logout, protected requests, all local query types, filters, grouped results, Grad-CAM and comparison pages. The outfit sample returned three groups and 15 matches. A separate local image returned five groups and 25 matches.
- Dashboard restoration checks used mocked API responses and saved evaluation assets. **Live password recovery and live online search were not verified during final integration testing.** External product responses were mocked to avoid API charges.

<details>
<summary>Optional benchmark reproduction</summary>

These commands **overwrite the corresponding duplicate-aware reports**. Use a separate checkout to retain the published results. Point `$images` at the folder containing the actual catalogue photos.

```powershell
$images = (Resolve-Path .\data\images).Path
Push-Location backend
try {
    ..\.venv\Scripts\python.exe -m evaluation.evaluation --model resnet50 --image-dir $images
    ..\.venv\Scripts\python.exe -m evaluation.evaluation --model clip --image-dir $images
} finally {
    Pop-Location
}
```

</details>

## Known limitations

- Reflections can appear as separate product groups. Similar overlapping shoes can merge incorrectly, and occluded pairs can split. The detector can miss skirts in full outfits or produce duplicate regions for a single item.
- CLIP can return weak matches where ResNet50 returns an empty group. A high similarity score does not guarantee a match in color, shape or pattern. The catalogue has limited coverage of some styles, including red floral shirts.
- SHA-256 detects identical files. Re-encoded photographs and visually similar variants can still appear together. Deduplication runs independently for each product group.
- Independent box annotations and human relevance ratings were unavailable. Detection precision, localization accuracy and subjective visual relevance remain unmeasured.
- The development configuration uses local HTTP, fixed browser origins and a local session cookie. Production deployment and security hardening have not been validated.

### Future improvements

Priorities are to collect independent bounding-box annotations and blinded relevance ratings, improve difficult crops and near-duplicate handling, and reduce CPU detection latency while retaining small-object accuracy. Live recovery, online provider behavior and deployment security need separate validation.

## Team contributions

The repository history records the following contributions across the project branches.

| Contributor | Work |
|---|---|
| Sai Abhinay | Project integration, FAISS indexing, multimodal retrieval, ranking, model comparison and V2 application |
| Onkar Dudhale | Dataset management, image input validation, React frontend, authentication and password reset implementation |
| Manoj Kumar Cherukuri | Image preprocessing, feature extraction and early index building |
| Hariom Gurjar | Embedding generation, normalization and tests |
| Sriman (`SRIMAN2004`) | Similarity search and retrieval evaluation |
| `raokeshava34-svg` | Early application, feature and web interface files |
