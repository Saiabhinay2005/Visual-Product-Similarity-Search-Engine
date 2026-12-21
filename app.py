import base64
import io
import json
import time
from pathlib import Path
from urllib.parse import urlsplit
import ipaddress
import socket

import faiss
import numpy as np
import requests
from PIL import Image
from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool
from feature import FeatureExtractor

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / 'data'
if not DATASET_DIR.is_dir():
    raise RuntimeError(f'Dataset folder not found: {DATASET_DIR}')
TRAINED_DIR = BASE_DIR / 'trained' / 'trained'
STATIC_DIR = BASE_DIR / 'static1'
MAX_BYTES = 10 * 1024 * 1024
app = FastAPI(title='Visual Product Similarity Search')
app.mount('/static', StaticFiles(directory=STATIC_DIR), name='static')
templates = Jinja2Templates(directory=BASE_DIR / 'templates')
index = faiss.read_index(str(TRAINED_DIR / 'hnsw_index.faiss'))
index.hnsw.efSearch = 128
metadata = json.loads((TRAINED_DIR / 'metadata.json').read_text(encoding='utf-8'))
if len(metadata) != index.ntotal or index.d != 2048 or index.metric_type != faiss.METRIC_INNER_PRODUCT:
    raise RuntimeError('Index and metadata are incompatible with this application')
extractor = FeatureExtractor()
flat = faiss.IndexFlatIP(index.d)
embeddings = np.load(TRAINED_DIR / 'embeddings.npy', mmap_mode='r')
if embeddings.shape != (index.ntotal, index.d):
    raise RuntimeError('Embedding shape mismatch')
flat.add(np.ascontiguousarray(embeddings, dtype=np.float32))


image_files = {}
for p in DATASET_DIR.rglob('*'):
    if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'}:
        image_files.setdefault(p.name.lower(), []).append(p)

def resolve_image(row):
    rel = row['image_path'].replace('\\', '/')
    for candidate in (BASE_DIR / rel, DATASET_DIR / rel):
        p = candidate.resolve()
        if p.is_relative_to(DATASET_DIR.resolve()) and p.is_file():
            return p
    matches = image_files.get(Path(rel).name.lower(), [])
    return matches[0] if len(matches) == 1 else None

paths = [resolve_image(row) for row in metadata]
print(f'Dataset directory: {DATASET_DIR}')
print(f'Indexed products: {index.ntotal}; local images resolved: {sum(p is not None for p in paths)}')

@app.get('/products/{idx}', name='product_image')
def product_image(idx: int):
    if not 0 <= idx < len(paths) or paths[idx] is None:
        raise HTTPException(404, 'Product image unavailable locally')
    return FileResponse(paths[idx])

def decode_image(data):
    if len(data) > MAX_BYTES:
        raise HTTPException(413, 'Maximum image size is 10 MB')
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.width * im.height > 25_000_000:
                raise ValueError('Image too large')
            return im.convert('RGB')
    except (OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, 'Invalid or oversized image')

def fetch_image(url):
    try:
        u = urlsplit(url)
        if u.scheme not in ('http', 'https') or not u.hostname or u.username or u.password or u.port not in (None, 80, 443):
            raise ValueError()
        addresses = socket.getaddrinfo(u.hostname, u.port or (443 if u.scheme == 'https' else 80))
        if not addresses or any(not ipaddress.ip_address(a[4][0]).is_global for a in addresses):
            raise ValueError()
        with requests.Session() as session:
            session.trust_env = False
            with session.get(url, stream=True, timeout=(5, 10), allow_redirects=False) as response:
                if response.status_code != 200:
                    raise ValueError()
                data = bytearray()
                start = time.monotonic()
                for chunk in response.iter_content(65536):
                    data.extend(chunk)
                    if len(data) > MAX_BYTES or time.monotonic() - start > 20:
                        raise ValueError()
        return decode_image(data)
    except (requests.RequestException, OSError, ValueError):
        raise HTTPException(400, 'Use a reachable public direct image URL (no redirects, max 10 MB)')

FIELDS = ('name', 'productDisplayName', 'category', 'masterCategory', 'subCategory', 'articleType', 'baseColour', 'description', 'brand', 'text')

def search_products(image, text_filter='', mode='hnsw'):
    query = extractor.extract(image)
    engine = flat if mode == 'flat' else index
    terms = text_filter.lower().split()
    k = min(index.ntotal, 100 if terms else 5)
    while True:
        scores, ids = engine.search(query, k)
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            idx = int(idx)
            row = metadata[idx]
            searchable = ' '.join(str(row.get(f, '')) for f in FIELDS).lower()
            if terms and not all(t in searchable for t in terms):
                continue
            results.append({'id': idx, 'name': row.get('name') or row.get('productDisplayName') or Path(row['image_path']).stem,
                            'category': row.get('category') or row.get('articleType') or '',
                            'similarity': float(score), 'available': paths[idx] is not None,
                            'why': 'Retrieved by proximity of normalized ResNet50 visual embeddings.'})
            if len(results) == 5:
                break
        if len(results) == 5 or k >= index.ntotal:
            return results
        k = min(index.ntotal, k * 2)

async def query_image(file, image_url):
    if file and file.filename:
        return decode_image(await file.read(MAX_BYTES + 1))
    if image_url.strip():
        return await run_in_threadpool(fetch_image, image_url.strip())
    raise HTTPException(400, 'Upload an image or enter an image URL')

def context(**kwargs):
    return dict(total_products=index.ntotal, results=[], query_image=None, elapsed=None, error=None, text_filter='', mode='hnsw', **{}) | kwargs

@app.get('/', response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request=request, name='index.html', context=context())

@app.post('/search', response_class=HTMLResponse)
async def search(request: Request, file: UploadFile | None = File(None), image_url: str = Form(''), text_filter: str = Form(''), mode: str = Form('hnsw')):
    start = time.perf_counter()
    try:
        image = await query_image(file, image_url)
        results = await run_in_threadpool(search_products, image, text_filter, mode)
    except HTTPException as e:
        return templates.TemplateResponse(request=request, name='index.html', context=context(error=e.detail, text_filter=text_filter, mode=mode), status_code=e.status_code)
    preview = image.copy()
    preview.thumbnail((500, 500))
    buf = io.BytesIO()
    preview.save(buf, format='JPEG')
    return templates.TemplateResponse(request=request, name='index.html', context=context(results=results, query_image='data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode(), elapsed=round(time.perf_counter()-start, 3), text_filter=text_filter, mode=mode))

@app.post('/api/search')
async def api_search(file: UploadFile | None = File(None), image_url: str = Form(''), text_filter: str = Form(''), mode: str = Form('hnsw')):
    start = time.perf_counter()
    image = await query_image(file, image_url)
    results = await run_in_threadpool(search_products, image, text_filter, mode)
    return {'results': results, 'total_results': len(results), 'response_seconds': round(time.perf_counter()-start, 3)}

@app.get('/health')
def health():
    return {'status': 'running', 'indexed_products': index.ntotal, 'dimensions': index.d, 'local_images': sum(p is not None for p in paths)}

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8000)
