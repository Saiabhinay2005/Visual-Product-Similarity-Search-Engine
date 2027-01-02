# Visual Product Similarity Search Engine

Search **44,434 fashion products across 142 categories** with an image, text, or both. The project aims to find visually and semantically relevant products, handle several items in a single outfit, and show how each recommendation was ranked. It also compares exact and approximate retrieval using saved evaluation results.

[First-time Windows setup](#first-time-windows-setup) · [Daily startup](#daily-startup) · [API](#api) · [Evaluation](#evaluation) · [Testing](#testing) · [Known limitations](#known-limitations)

## Features

Register, log in and log out through the React interface. The app restores the session on refresh and redirects unauthenticated users to login. Password recovery pages and API routes exist, but live email delivery and the complete reset flow remain unverified.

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

The dashboard includes searchable categories, upload and URL previews, a reset button, group-specific product details and an About page. Online results can include an image, store, price and external product link. The online path sends one query to the provider per search, without expanding it into per-object requests.

## Architecture

| Layer | Implementation |
|---|---|
| Browser | React 19, React Router, Axios, Vite, Tailwind CSS and the original V2 dashboard stylesheet |
| Application | Python, FastAPI, Uvicorn, Pydantic, Pillow, NumPy and pandas. The authenticated Jinja2 interface remains available. |
| Accounts | PostgreSQL 16 in Docker, SQLAlchemy, psycopg2 and Alembic. Password hashing uses pwdlib with Argon2. PyJWT handles session tokens. |
| Vision and search | PyTorch, torchvision ResNet50, Hugging Face Transformers for CLIP and Grounding DINO, CPU FAISS |
| Optional services | KaggleHub for dataset access, SMTP for password recovery and SerpAPI for online products |

### Request workflow

1. React uses the credentialed Axios client to call `/api/auth/me`. FastAPI verifies the JWT in the HTTP-only `access_token` cookie and looks up the active user in PostgreSQL. The dashboard loads filters and saved comparison data from `/api/search-options`.
2. Search submits one multipart request to `/api/search`. FastAPI validates the inputs. Online requests use the external provider. Local keyword queries search metadata directly. Semantic text queries use CLIP.
3. Local image queries use Grounding DINO proposals and CLIP category verification. The pipeline groups likely shoe pairs and adjusts heavily occluded garment crops. Hat-only proposals require independent CLIP agreement. CLIP can correct a proposed region to a scarf. Manual category filtering and whole-image fallback apply before retrieval.
4. The backend reuses loaded models, batches compatible crops and reuses CLIP crop embeddings when the inputs match. It searches the saved FAISS indexes or eligible catalogue vectors, scores candidates and removes duplicates.
5. React renders the returned image preview, boxes, crops, group results and actual retrieval mode. A ResNet50 Grad-CAM request sends the original image or URL, product ID and any group box to `/api/explain`. Catalogue photos are served from disk. PostgreSQL stores account and recovery data.

### Repository layout

| Path | Purpose |
|---|---|
| `frontend/src/App.jsx`, `frontend/src/components/`, `frontend/src/pages/` | Protected dashboard, navbar, sidebar, search, comparison, About and account pages |
| `frontend/src/api/axios.js`, `frontend/src/context/AuthContext.jsx` | API base URL, credentials and session state |
| `frontend/src/dashboard.css`, `frontend/src/index.css` | Dashboard integration and frontend styles |
| `auth/`, `database/connection.py` | Account routes, schemas, authentication, ORM models and database sessions |
| `alembic.ini`, `alembic/versions/`, `alembic/env.py` | Database migrations and SQLAlchemy configuration |
| `email_service.py`, `password_reset.py` | SMTP delivery and password reset helpers |
| `app.py`, `config.py` | API routes, application lifecycle, model settings, and category mapping |
| `templates/`, `static/` | Jinja templates, JavaScript, and CSS |
| `data/`, `preprocessing/` | Source metadata, local photos, input validation, preprocessing, and detection |
| `feature_extraction/`, `indexing/` | Encoders, embedding utilities, and FAISS index management |
| `retrieval/` | ResNet50, CLIP, keyword and online search, and Grad-CAM in `explainability.py` |
| `outputs/` | Production catalogue, split IDs, product mappings, embeddings, and indexes |
| `evaluation/`, `benchmark/` | Split handling, metric calculations, historical results, and duplicate-aware results |
| `tests/`, `Docs/` | Regression tests, project notes, and reference material |

## Dataset and retrieval configuration

The catalogue comes from the [Fashion Product Text Images Dataset](https://www.kaggle.com/datasets/nirmalsankalana/fashion-product-text-images-dataset). The raw CSV in `data/data.csv` contains 44,441 records. Cleaning retained 44,434 unique product IDs in `outputs/metadata.csv`. Color and gender tags are extracted from product names and can be missing or inaccurate.

- **ResNet50** uses torchvision ImageNet V2 weights. `preprocessing/preprocess.py` applies EXIF orientation, RGB conversion, white compositing for transparency, aspect-ratio-preserving resize and white padding to 224 × 224, then ImageNet normalization. Output dimension is **2,048**.
- **CLIP** uses `openai/clip-vit-base-patch32` and its image/text processor. Both encoders produce **512-dimensional** vectors. Selected crops receive aspect-ratio-preserving preparation before CLIP processing.
- **Grounding DINO** uses `IDEA-Research/grounding-dino-tiny`. Its detection confidence and CLIP verification cosine are separate scores.
- **FAISS** uses inner product on L2-normalized vectors. `IndexFlatIP` is exact. `IndexHNSWFlat` uses `M=32`, `efConstruction=200` and `efSearch=64`. Unrestricted HNSW can fall back to Flat. Category, color or gender restrictions use exact similarity over eligible vectors. Detected categories often trigger this path.
- **Ranking** applies a 0.5 cosine cutoff for ResNet50 and uses 80% cosine plus 20% CIELAB-based color similarity when color is available. CLIP ranks by cosine similarity. Both vector engines check normalized names and cached SHA-256 photo digests in final score order. Cache entries depend on file path and modification time.

## First-time Windows setup

Use PowerShell with Git, Git LFS, Python 3.12, Node.js 22 with npm and Docker Desktop running Linux containers. The local environment used Python 3.12.4 and Node.js 22.16.0. Docker runs PostgreSQL only. Run Python and Node on Windows.

### 1. Obtain the integrated checkout

**Branch availability.** The integration was tested in the `feature/auth-integration` working tree. A clone includes only published commits. If the integration branch or its files have not been published, obtain the complete working copy from the team before continuing. The V2 reference at `57c8064` alone lacks the React and authentication integration.

Once the branch is available remotely, run:

```powershell
git lfs install
git clone --branch feature/auth-integration https://github.com/Saiabhinay2005/Visual-Product-Similarity-Search-Engine.git
Set-Location Visual-Product-Similarity-Search-Engine
git lfs pull
git lfs ls-files
Get-Item .\frontend\package-lock.json, .\auth\routes.py, .\database\connection.py, .\alembic.ini
```

If you already have the integrated working copy, start in its root and skip cloning. The six Git LFS objects total about 1.29 GiB. Each of `outputs/resnet50/` and `outputs/clip/` should contain `embeddings.npy`, `flat_index.faiss`, `hnsw_index.faiss`, and a matching `product_mapping.json`. The production application loads the saved indexes and mappings. The evaluation uses the saved embeddings. If the large files are still small text pointers, resolve Git LFS access before running either workflow.

### 2. Install dependencies

Run commands from the repository root unless a step changes directory. Using the virtual environment's executable directly avoids PowerShell activation policy issues.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
npm.cmd --prefix frontend ci
```

### 3. Configure the backend

Create an ignored `.env` file beside `app.py`. Preserve any existing configuration. Use these placeholders as a guide and replace both secrets locally. The example database and role are local setup choices. Keep them consistent with the container commands below.

```dotenv
DATABASE_URL=postgresql+psycopg2://visualfind:REPLACE_DB_PASSWORD@127.0.0.1:5432/visualfind
JWT_SECRET_KEY=REPLACE_JWT_SECRET
JWT_ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=30
```

For a **new** installation, this optional PowerShell block creates the file above with independent random secrets. Use it instead of creating the file manually. Exclusive creation prevents overwriting an existing file.

```powershell
@'
from secrets import token_hex

with open(".env", "x", encoding="utf-8") as config:
    config.write(f"DATABASE_URL=postgresql+psycopg2://visualfind:{token_hex(24)}@127.0.0.1:5432/visualfind\n")
    config.write(f"JWT_SECRET_KEY={token_hex(32)}\n")
    config.write("JWT_ALGORITHM=HS256\nACCESS_TOKEN_EXPIRE_MINUTES=30\n")
'@ | .\.venv\Scripts\python.exe -
```

For manual configuration, URL-encode special characters in the database password within `DATABASE_URL`. The login cookie has a fixed 30-minute maximum age. Keep the token lifetime aligned for local testing.

The following settings are optional for local catalogue use. Add only the services you intend to use, replacing the placeholders with private values. Keep secrets out of Git, React code and `VITE_*` variables.

```dotenv
SERPAPI_API_KEY=REPLACE_WITH_PRIVATE_API_KEY
MAIL_USERNAME=sender@example.com
MAIL_PASSWORD=REPLACE_WITH_SMTP_PASSWORD
MAIL_FROM=sender@example.com
MAIL_SERVER=smtp.gmail.com
MAIL_PORT=587
MAIL_STARTTLS=True
MAIL_SSL_TLS=False
```

### 4. Create PostgreSQL and apply migrations

For a fresh database, the following commands pass the password from the local SQLAlchemy URL to Docker without putting it in the command line. The container binds only to the local machine and persists data in a named volume.

```powershell
$env:POSTGRES_PASSWORD = .\.venv\Scripts\python.exe -c "from database.connection import engine; print(engine.url.password)"
try {
    docker run --name visualfind-postgres `
        -e POSTGRES_USER=visualfind -e POSTGRES_DB=visualfind -e POSTGRES_PASSWORD `
        -p 127.0.0.1:5432:5432 -v visualfind-pgdata:/var/lib/postgresql/data `
        -d postgres:16
} finally {
    Remove-Item Env:POSTGRES_PASSWORD
}
docker exec visualfind-postgres pg_isready -U visualfind -d visualfind
```

Wait until `pg_isready` reports that PostgreSQL is accepting connections. If the container already exists, use `docker start visualfind-postgres` and the credentials used when it was initialized. Changing `.env` alone does not change the password in an existing database.

```powershell
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m alembic current
```

Alembic reads `DATABASE_URL` through `database/connection.py`. Revision `d0557d887adc` creates `users` and `31450074dea4` adds `password_reset_tokens`. Run the upgrade again after pulling new migrations.

### 5. Supply catalogue images and model weights

The raw image collection is excluded from Git. Place the original files directly under `data/images/` or `data/data/`, with filenames matching the metadata's `image_path` column. The app uses the first existing directory in that order. If neither exists, it asks KaggleHub for the cached or downloaded dataset. Avoid leaving an empty image directory that shadows the correct one.

The first startup loads ResNet50 and CLIP. The first automatic image search loads Grounding DINO. Allow network access for any missing dataset or pretrained weights, or prepopulate the local caches. Training, embedding generation and index rebuilding are unnecessary for this setup.

Continue with the two application terminals below. The newly created container is already running.

## Daily startup

Start Docker Desktop. If PostgreSQL is stopped, start it and check readiness. Use the role and database from your local setup.

```powershell
docker start visualfind-postgres
docker exec visualfind-postgres pg_isready -U visualfind -d visualfind
```

**Terminal 1 — FastAPI**, from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — React**, from the repository root:

```powershell
npm.cmd --prefix frontend run dev -- --host localhost --port 5173 --strictPort
```

Open [React](http://localhost:5173/), [register](http://localhost:5173/register) and [log in](http://localhost:5173/login). Try `test_image.jpg` with **Local Catalogue** selected. The initial choices are ResNet50 and HNSW.

The [FastAPI backend](http://localhost:8000/) serves the authenticated legacy dashboard. [Interactive API documentation](http://localhost:8000/docs) is available separately. Use `localhost` consistently in the browser. The configured CORS origin is `http://localhost:5173` and Axios sends credentials to `http://localhost:8000`. If `/api/search-options` returns 404, check for an older server on port 8000. A current server returns 401 before login.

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

The evaluator keeps one representative per identical photo, prefers the gallery, and excludes photos with conflicting category or color labels. It uses **34,972 gallery photos and 8,638 test queries** for both models. It builds temporary gallery-only indexes from existing embeddings. The original split IDs and production indexes stay intact.

### Unrestricted vector search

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

### Previously measured end-to-end performance

On an Intel Core i7-1165G7, warm automatic search averaged **9.18 s for ResNet50** and **9.07 s for CLIP** across 17 images per model. Direct unfiltered HNSW requests averaged **176 ms** and **137 ms** respectively across 12 catalogue images per model. These local API measurements include serialization and exclude network transit, process startup, and browser rendering. The workloads differ. Detection dominates the automatic path and CPU load affects timings.

These measurements come from the linked evaluation report and predate the latest crop, verification and duplicate-removal changes. The Model Comparison page reads the saved metrics and confusion matrices directly.

## Testing

From the repository root, use the project interpreter and the frontend's installed tools.

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
npm.cmd --prefix frontend run build
Push-Location frontend
.\node_modules\.bin\eslint.cmd src/App.jsx src/components/Navbar.jsx src/components/Sidebar.jsx src/pages/Home.jsx src/pages/ModelComparison.jsx src/pages/About.jsx
Pop-Location
```

**Recorded validation**

- The final integration run passed **127 backend tests** and the React production build. The automated authentication tests in `tests/test_search_auth.py` use isolated SQLite. Live browser checks separately exercised local PostgreSQL, registration, login, session persistence, logout, unauthorized requests and expired sessions.
- Live integration used the React development server and the current FastAPI code on a temporary port because an older process occupied 8000. It covered upload and public URL search, both encoders, both indexes, keyword, semantic and combined queries, filters, actual mode display, explanations, one ResNet50 Grad-CAM request, reset, comparison, all four matrices and About.
- `test_image.jpg` returned three groups and 15 recommendations with ResNet50. `test_image1.jpg` returned five groups and 25 recommendations with CLIP. Both checks verified crop previews and box alignment. Extra local test images may be absent from a fresh checkout.
- The subsequent React dashboard restoration passed a production build, focused ESLint and desktop/mobile browser checks using mocked API responses, saved metrics and original matrix images. It did not repeat live inference.
- **Live password recovery and live online search were not verified during final integration testing.** Online checks used a mocked provider to avoid SerpAPI charges.

### Optional benchmark reproduction

To reproduce the duplicate-aware benchmark, point both commands at the same local catalogue directory. These commands **overwrite the corresponding results under `benchmark/duplicate_aware/`**. Use a separate checkout to retain the published run unchanged.

```powershell
$images = '.\data\images'
.\.venv\Scripts\python.exe -m evaluation.evaluation --model resnet50 --image-dir $images
.\.venv\Scripts\python.exe -m evaluation.evaluation --model clip --image-dir $images
```

## Known limitations

- Reflections can appear as separate product groups. Similar overlapping shoes can merge incorrectly, and occluded pairs can split. The detector can miss skirts in full outfits or produce duplicate regions for a single item.
- CLIP can return weak matches where ResNet50 returns an empty group. A high similarity score does not guarantee a match in color, shape or pattern. The catalogue has limited coverage of some styles, including red floral shirts.
- SHA-256 detects identical files. Re-encoded photographs and visually similar variants can still appear together. Deduplication runs independently for each product group.
- Independent box annotations and human relevance ratings were unavailable. Detection precision, localization accuracy and subjective visual relevance remain unmeasured.
- The development configuration uses local HTTP, fixed browser origins and a local session cookie. Production deployment and security hardening have not been validated.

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
