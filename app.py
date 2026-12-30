from auth.routes import router as auth_router
import base64
import time
from io import BytesIO
from contextlib import asynccontextmanager

import requests
from PIL import Image
from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from config import BASE_DIR, TOP_K
from image_input import load_image
from similarity_search import SimilaritySearch
from embeddings import resolve_image_dir, resolve_image_path
from preprocess import prepare_image

from fastapi.middleware.cors import CORSMiddleware

# Load model, indexes and image directory
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.image_dir = resolve_image_dir(download=True).resolve()
    app.state.search_engine = SimilaritySearch(
    image_dir=app.state.image_dir
    )
    yield


app = FastAPI(
    title="Visual Product Similarity Search Engine",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(auth_router)

app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static"
)

templates = Jinja2Templates(directory=BASE_DIR / "templates")


# Generate query image preview
def create_preview(image: Image.Image) -> str:
    buffer = BytesIO()
    prepare_image(image).save(buffer, format="JPEG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return f"data:image/jpeg;base64,{encoded}"


# Common search functionality
def search_products(
    request: Request,
    file: UploadFile | None,
    image_url: str,
    mode: str,
    include_preview: bool = True
) -> dict:

    start = time.perf_counter()
    image_url = image_url.strip()

    if mode not in ("flat", "hnsw"):
        raise ValueError("Invalid search mode.")

    if file and file.filename and image_url:
        raise ValueError("Provide either an image file or an image URL.")

    if file and file.filename:
        image = load_image(file.file)

    elif image_url:
        image = load_image(image_url)

    else:
        raise ValueError("Please upload an image or enter an image URL.")

    results = request.app.state.search_engine.search(
        image,
        top_k=TOP_K,
        mode=mode
    )

    for product in results:
        product["image_url"] = str(
            request.url_for(
                "product_image",
                product_id=product["product_id"]
            )
        )

    data = {
        "results": results,
        "total_results": len(results),
        "mode": mode
    }

    if include_preview:
        data["query_image"] = create_preview(image)

    data["response_seconds"] = round(
        time.perf_counter() - start, 4
    )

    return data


# Render HTML page
def render_page(
    request: Request,
    status_code: int = 200,
    **data
):
    context = {
        "results": [],
        "query_image": None,
        "response_seconds": None,
        "error": None,
        "mode": "hnsw"
    }

    context.update(data)

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context=context,
        status_code=status_code
    )


# Homepage
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return render_page(request)


# HTML search endpoint
@app.post("/search", response_class=HTMLResponse)
def search(
    request: Request,
    file: UploadFile | None = File(None),
    image_url: str = Form(""),
    mode: str = Form("hnsw")
):
    try:
        data = search_products(
            request, file, image_url, mode
        )

        return render_page(request, **data)

    except ValueError as error:
        return render_page(
            request,
            status_code=400,
            error=str(error),
            mode=mode
        )

    except requests.RequestException:
        return render_page(
            request,
            status_code=400,
            error="Unable to download the image from the URL.",
            mode=mode
        )


# JSON search endpoint
@app.post("/api/search")
def api_search(
    request: Request,
    file: UploadFile | None = File(None),
    image_url: str = Form(""),
    mode: str = Form("hnsw")
):
    try:
        return search_products(
            request,
            file,
            image_url,
            mode,
            include_preview=False
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except requests.RequestException as error:
        raise HTTPException(
            status_code=400,
            detail="Unable to download the image from the URL."
        ) from error


# Serve product images
@app.get("/products/{product_id}")
def product_image(request: Request, product_id: str):
    engine = request.app.state.search_engine
    image_dir = request.app.state.image_dir

    if product_id not in engine.metadata.index:
        raise HTTPException(
            status_code=404,
            detail="Product not found."
        )

    filename = engine.metadata.loc[product_id, "image_path"]

    try:
        path = resolve_image_path(image_dir, filename).resolve()

    except ValueError as error:
        raise HTTPException(
            status_code=404,
            detail="Invalid image path."
        ) from error

    if not path.is_relative_to(image_dir) or not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Image not found."
        )

    return FileResponse(path)
