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
from preprocessing.image_input import load_image
from preprocessing.preprocess import prepare_image
from feature_extraction.embeddings import (
    resolve_image_dir,
    resolve_image_path
)
from retrieval.similarity_search import SimilaritySearch
from retrieval.clip_search import CLIPSearch
from retrieval.text_search import search_text
from retrieval.external_search import search_online

from threading import Lock
from preprocessing.object_detection import ObjectDetector
# Load models, indexes and dataset images
@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.image_dir = resolve_image_dir(
        download=True
    ).resolve()

    app.state.resnet_engine = SimilaritySearch(
        image_dir=app.state.image_dir
    )

    app.state.clip_engine = CLIPSearch()

    # Load object detector only when requested
    app.state.object_detector = None

    # Prevent duplicate model initialization
    app.state.detector_lock = Lock()

    yield


app = FastAPI(
    title="Visual Product Similarity Search Engine",
    version="2.0",
    lifespan=lifespan
)

app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static"
)

templates = Jinja2Templates(
    directory=BASE_DIR / "templates"
)


# Generate query image preview
def create_preview(image: Image.Image) -> str:

    buffer = BytesIO()

    prepare_image(image).save(
        buffer,
        format="JPEG"
    )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    return f"data:image/jpeg;base64,{encoded}"


# Common search functionality
def search_products(
    request: Request,
    file: UploadFile | None,
    image_url: str,
    text: str,
    model: str,
    mode: str,
    category: str,
    color: str,
    gender: str,
    source: str,
    include_preview: bool = True
) -> dict:

    start = time.perf_counter()

    image_url = image_url.strip()
    text = text.strip()

    image = None

    # Validate search settings
    if model not in ("resnet50", "clip"):
        raise ValueError("Invalid model.")

    if mode not in ("flat", "hnsw"):
        raise ValueError("Invalid search mode.")

    if source not in ("local", "online"):
        raise ValueError("Invalid search source.")

    # Validate image input
    if file and file.filename and image_url:
        raise ValueError(
            "Provide either an image file or an image URL."
        )

    if file and file.filename:
        image = load_image(file.file)

    elif image_url:
        image = load_image(image_url)

    if image is None and not text:
        raise ValueError(
            "Provide an image, image URL or text."
        )

    # Optional external online search
    if source == "online":

        online_text = " ".join(
            value.strip()
            for value in (text, category, color, gender)
            if value.strip()
        )

        results = search_online(
            image=image,
            text=online_text,
            top_k=TOP_K
        )

    # Local CLIP search
    elif model == "clip":

        results = request.app.state.clip_engine.search(
            image=image,
            text=text,
            top_k=TOP_K,
            mode=mode,
            category=category,
            color=color,
            gender=gender
        )

    # Local ResNet50 image search
    elif image is not None:

        if text:
            raise ValueError(
                "Select CLIP for combined image and text search."
            )

        results = request.app.state.resnet_engine.search(
            image=image,
            top_k=TOP_K,
            mode=mode,
            category=category,
            color=color,
            gender=gender
        )

    # Local keyword-based text search
    else:

        results = search_text(
            metadata=request.app.state.resnet_engine.metadata,
            text=text,
            top_k=TOP_K,
            category=category,
            color=color,
            gender=gender
        )

    # Generate image URLs for local products
    if source == "local":

        for product in results:

            product["image_url"] = str(
                request.url_for(
                    "product_image",
                    product_id=product["product_id"]
                )
            )

            # Missing descriptions must be JSON compatible
            if "description" in product:
                product["description"] = str(
                    product["description"]
                )

    data = {
        "results": results,
        "total_results": len(results),
        "model": model,
        "mode": mode,
        "source": source,
        "text": text,
        "image_url": image_url,
        "category": category,
        "color": color,
        "gender": gender
    }

    if include_preview and image is not None:
        data["query_image"] = create_preview(image)

    data["response_seconds"] = round(
        time.perf_counter() - start,
        4
    )

    return data


# Render HTML page
def render_page(
    request: Request,
    status_code: int = 200,
    **data
):

    metadata = request.app.state.resnet_engine.metadata

    context = {
        "results": [],
        "total_results": 0,
        "query_image": None,
        "response_seconds": None,
        "error": None,
        "model": "resnet50",
        "mode": "hnsw",
        "source": "local",
        "text": "",
        "image_url": "",
        "category": "",
        "color": "",
        "gender": "",
        "categories": sorted(
            metadata["category"].dropna().unique().tolist()
        ),
        "colors": sorted(
            metadata["color"].dropna().unique().tolist()
        ),
        "genders": sorted(
            metadata["gender"].dropna().unique().tolist()
        )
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
    text: str = Form(""),
    model: str = Form("resnet50"),
    mode: str = Form("hnsw"),
    category: str = Form(""),
    color: str = Form(""),
    gender: str = Form(""),
    source: str = Form("local")
):

    settings = {
        "model": model,
        "mode": mode,
        "source": source,
        "text": text,
        "image_url": image_url,
        "category": category,
        "color": color,
        "gender": gender
    }

    try:

        data = search_products(
            request,
            file,
            image_url,
            text,
            model,
            mode,
            category,
            color,
            gender,
            source
        )

        return render_page(request, **data)

    except ValueError as error:

        return render_page(
            request,
            status_code=400,
            error=str(error),
            **settings
        )

    except requests.RequestException:

        return render_page(
            request,
            status_code=502,
            error="Unable to complete the external request.",
            **settings
        )


# JSON search endpoint
@app.post("/api/search")
def api_search(
    request: Request,
    file: UploadFile | None = File(None),
    image_url: str = Form(""),
    text: str = Form(""),
    model: str = Form("resnet50"),
    mode: str = Form("hnsw"),
    category: str = Form(""),
    color: str = Form(""),
    gender: str = Form(""),
    source: str = Form("local")
):

    try:

        return search_products(
            request,
            file,
            image_url,
            text,
            model,
            mode,
            category,
            color,
            gender,
            source,
            include_preview=False
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except requests.RequestException as error:

        raise HTTPException(
            status_code=502,
            detail="Unable to complete the external request."
        ) from error
# Detect individual products in an image
@app.post("/api/detect")
def detect_products(
    request: Request,
    file: UploadFile | None = File(None),
    image_url: str = Form("")
):

    start = time.perf_counter()

    try:

        image_url = image_url.strip()

        # Validate image input
        if file and file.filename and image_url:
            raise ValueError(
                "Provide either an image file or an image URL."
            )

        if file and file.filename:
            image = load_image(file.file)

        elif image_url:
            image = load_image(image_url)

        else:
            raise ValueError("Provide an image.")

        image = image.convert("RGB")

        state = request.app.state

        # Initialize and reuse the object detector
        with state.detector_lock:

            if state.object_detector is None:

                state.object_detector = ObjectDetector(
                    state.clip_engine.extractor
                )

            objects = state.object_detector.detect(image)

        # Generate individual product crops
        for obj in objects:

            cropped_image = image.crop(tuple(obj["box"]))

            cropped_image.thumbnail((1024, 1024))

            buffer = BytesIO()

            cropped_image.save(
                buffer,
                format="JPEG",
                quality=95
            )

            encoded = base64.b64encode(
                buffer.getvalue()
            ).decode("utf-8")

            obj["cropped_image"] = (
                f"data:image/jpeg;base64,{encoded}"
            )

        # Generate original image preview
        preview = image.copy()
        preview.thumbnail((1024, 1024))

        buffer = BytesIO()
        preview.save(buffer, format="JPEG")

        encoded = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        return {
            "objects": objects,
            "total_objects": len(objects),
            "image_width": image.width,
            "image_height": image.height,
            "query_image": f"data:image/jpeg;base64,{encoded}",
            "response_seconds": round(
                time.perf_counter() - start,
                4
            )
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except requests.RequestException as error:

        raise HTTPException(
            status_code=502,
            detail="Unable to complete the external request."
        ) from error

# Serve local product images
@app.get("/products/{product_id}")
def product_image(
    request: Request,
    product_id: str
):

    engine = request.app.state.resnet_engine
    image_dir = request.app.state.image_dir

    if product_id not in engine.metadata.index:

        raise HTTPException(
            status_code=404,
            detail="Product not found."
        )

    filename = engine.metadata.loc[
        product_id,
        "image_path"
    ]

    try:

        path = resolve_image_path(
            image_dir,
            filename
        ).resolve()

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