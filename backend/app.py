import base64
import json
import os
import time

from io import BytesIO
from threading import Lock
from contextlib import asynccontextmanager

import requests
import torch

from PIL import Image, ImageOps

from fastapi import (
    Depends,
    FastAPI,
    Request,
    UploadFile,
    File,
    Form,
    HTTPException
)
from auth.routes import get_current_user, router as auth_router

from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from config import (
    BACKEND_DIR,
    BASE_DIR,
    TOP_K,
    DETECTION_CATEGORY_MAP
)

from preprocessing.image_input import load_image
from preprocessing.object_detection import ObjectDetector
from preprocessing.preprocess import prepare_image

from feature_extraction.embeddings import (
    resolve_image_dir,
    resolve_image_path
)

from retrieval.similarity_search import SimilaritySearch
from retrieval.clip_search import CLIPSearch
from retrieval.text_search import search_text
from retrieval.external_search import search_online
from retrieval.explainability import generate_gradcam
from fastapi.middleware.cors import CORSMiddleware

# Load models, indexes and dataset images
@asynccontextmanager
async def lifespan(app: FastAPI):

    # On CPU, use up to eight logical processors for the serialized detector.
    # Respect explicit thread limits and existing larger pools.
    if not torch.cuda.is_available() and not (
        os.getenv("OMP_NUM_THREADS") or os.getenv("MKL_NUM_THREADS")
    ):
        threads = min(os.cpu_count() or 1, 8)
        if threads > torch.get_num_threads():
            torch.set_num_threads(threads)

    app.state.image_dir = resolve_image_dir(
        download=True
    ).resolve()

    app.state.resnet_engine = SimilaritySearch(
        image_dir=app.state.image_dir
    )

    app.state.clip_engine = CLIPSearch(image_dir=app.state.image_dir)

    # Load object detector only when required
    app.state.object_detector = None

    # Prevent simultaneous detector initialization and inference
    app.state.detector_lock = Lock()

    yield


app = FastAPI(
    title="Visual Product Similarity Search Engine",
    version="2.0",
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

EVALUATION_DIR = BASE_DIR / "benchmark" / "duplicate_aware"


@app.get("/static/matrices/{model}_{mode}.png")
def confusion_matrix_image(model: str, mode: str):
    if model not in ("clip", "resnet50") or mode not in ("flat", "hnsw"):
        raise HTTPException(status_code=404)
    path = EVALUATION_DIR / model / "evaluation" / f"{mode}_top10_confusion_matrix.png"
    if not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path)


app.mount(
    "/static",
    StaticFiles(directory=BACKEND_DIR / "static"),
    name="static"
)

templates = Jinja2Templates(
    directory=BACKEND_DIR / "templates"
)


# Load and validate query image
def read_query_image(file, image_url):

    image_url = image_url.strip()

    if file and file.filename and image_url:

        raise ValueError(
            "Provide either an image file or an image URL."
        )

    if file and file.filename:
        image = load_image(file.file)

    elif image_url:
        image = load_image(image_url)

    else:
        return None

    # Correct image orientation
    image = ImageOps.exif_transpose(image)

    # Handle transparency using a white background
    if (
        image.mode in ("RGBA", "LA", "P")
        or "transparency" in image.info
    ):

        image = image.convert("RGBA")

        background = Image.new(
            "RGB", image.size, "white"
        )

        background.paste(
            image,
            mask=image.getchannel("A")
        )

        return background

    return image if image.mode == "RGB" else image.convert("RGB")


# Generate image preview while preserving aspect ratio
def create_preview(image: Image.Image):

    preview = image.convert("RGB")

    preview.thumbnail((1024, 1024))

    buffer = BytesIO()

    preview.save(
        buffer,
        format="JPEG",
        quality=95
    )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    return f"data:image/jpeg;base64,{encoded}"


# Initialize and reuse object detector
def get_detected_objects(request, image, crop_features=None):

    state = request.app.state

    with state.detector_lock:

        if state.object_detector is None:

            state.object_detector = ObjectDetector(
                state.clip_engine.extractor
            )

        objects = state.object_detector.detect(image, crop_features=crop_features)

    return objects


# Generate image URLs for local products
def add_product_urls(request, results):

    for product in results:

        product["image_url"] = str(
            request.url_for(
                "product_image",
                product_id=product["product_id"]
            )
        )

        if "description" in product:

            product["description"] = (
                str(product["description"])
                if product["description"] is not None
                else ""
            )

    return results


# Execute local retrieval using the selected model
def search_local(
    request,
    image,
    text,
    model,
    mode,
    category,
    color,
    gender,
    image_features=None,
    text_features=None
):

    state = request.app.state

    # CLIP image, text or combined search
    if model == "clip":

        results = state.clip_engine.search(
            image=image,
            text=text,
            image_features=image_features,
            text_features=text_features,
            top_k=TOP_K,
            mode=mode,
            category=category,
            color=color,
            gender=gender
        )

    # ResNet50 image search
    elif image is not None:

        if text:

            raise ValueError(
                "Select CLIP for combined image and text search."
            )

        results = state.resnet_engine.search(
            image=image,
            image_features=image_features,
            top_k=TOP_K,
            mode=mode,
            category=category,
            color=color,
            gender=gender
        )

    # Keyword-based text search
    else:

        results = search_text(
            metadata=state.resnet_engine.metadata,
            text=text,
            top_k=TOP_K,
            category=category,
            color=color,
            gender=gender
        )

    return add_product_urls(request, results)


# Retrieve similar products for every detected object
def search_detected_objects(
    request,
    image,
    objects,
    text,
    model,
    mode,
    category,
    color,
    gender,
    crop_features=None
):

    matched_objects = []
    all_results = []
    queries = []
    features = {}

    for obj in objects:

        labels = obj.get("retrieval_labels", [obj["label"]])
        # Use the newly verified crop for automatic search, retaining manual alternatives.
        if "source_detections" in obj and not category:
            labels = [obj["label"]]
        allowed_categories = [
            item
            for label in labels
            for item in DETECTION_CATEGORY_MAP.get(label, [])
        ]

        # A manual selection narrows the search to compatible crops.
        if category:
            allowed_categories = [
                item
                for item in allowed_categories
                if item.lower() == category.strip().lower()
            ]
            if not allowed_categories:
                continue

        matched_objects.append(obj)
        box = tuple(obj["box"])
        cropped_image = image.crop(box)
        query_image = cropped_image
        if model == "clip" and "source_detections" in obj:
            # Preserve both shoes or the full visible garment strip through CLIP's center crop.
            query_image = prepare_image(cropped_image)
        elif model == "clip" and crop_features and box in crop_features:
            features[len(queries)] = crop_features[box]
        queries.append((cropped_image, query_image, allowed_categories))

    state = request.app.state
    pending = [i for i in range(len(queries)) if i not in features]
    if len(pending) > 1:
        engine = state.clip_engine if model == "clip" else state.resnet_engine
        batch = engine.extractor.extract_batch([queries[i][1] for i in pending])
        features.update(zip(pending, batch))

    text_features = None
    if model == "clip" and text and len(queries) > 1:
        text_features = state.clip_engine.extractor.extract_text(text)

    for i, obj in enumerate(matched_objects):
        cropped_image, query_image, allowed_categories = queries[i]

        # Search only within related categories
        if allowed_categories:

            results = search_local(
                request=request,
                image=query_image,
                image_features=features.get(i),
                text_features=text_features,
                text=text,
                model=model,
                mode=mode,
                category=allowed_categories,
                color=color,
                gender=gender
            )

        else:

            results = []

        # Associate retrieved products with detected objects
        for product in results:

            product["object_id"] = obj["object_id"]
            product["object_label"] = obj["label"]

        # Store grouped retrieval results
        obj["cropped_image"] = create_preview(
            cropped_image
        )

        obj["results"] = results

        obj["total_results"] = len(results)

        all_results.extend(results)

    return matched_objects, all_results


# Common search functionality
def search_products(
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
    include_preview=True,
    auto_detect=True
):

    start = time.perf_counter()

    image_url = image_url.strip()
    text = text.strip()
    category = category.strip()
    color = color.strip()
    gender = gender.strip()

    # Validate search settings
    if model not in ("resnet50", "clip"):

        raise ValueError("Invalid model.")

    if mode not in ("flat", "hnsw"):

        raise ValueError("Invalid search mode.")

    if source not in ("local", "online"):

        raise ValueError("Invalid search source.")

    # Load query image only once
    image = read_query_image(
        file, image_url
    )

    if image is None and not text:

        raise ValueError(
            "Provide an image, image URL or text."
        )

    # ResNet50 does not support combined embeddings
    if (
        source == "local"
        and model == "resnet50"
        and image is not None
        and text
    ):

        raise ValueError(
            "Select CLIP for combined image and text search."
        )

    objects = []

    detection_seconds = 0.0

    search_scope = "text"

    # Optional online search
    if source == "online":

        online_text = " ".join(
            value
            for value in (
                text, category, color, gender
            )
            if value
        )

        results = search_online(
            image=image,
            text=online_text,
            top_k=TOP_K
        )

        search_scope = "online"

    # Automatic object detection for local image searches
    elif image is not None and auto_detect:

        detection_start = time.perf_counter()

        crop_features = {} if model == "clip" else None
        objects = get_detected_objects(request, image, crop_features)

        detection_seconds = round(
            time.perf_counter() - detection_start,
            4
        )

        objects, results = search_detected_objects(
            request=request,
            image=image,
            objects=objects,
            crop_features=crop_features,
            text=text,
            model=model,
            mode=mode,
            category=category,
            color=color,
            gender=gender
        )

        if objects:
            search_scope = "objects"

        # Honor the selected category even when no detection matches it.
        else:

            results = search_local(
                request=request,
                image=image,
                text=text,
                model=model,
                mode=mode,
                category=category,
                color=color,
                gender=gender
            )

            search_scope = "whole_image"

    # Text search or direct whole-image search
    else:

        results = search_local(
            request=request,
            image=image,
            text=text,
            model=model,
            mode=mode,
            category=category,
            color=color,
            gender=gender
        )

        if image is not None:

            search_scope = "whole_image"

    # Prepare search response
    modes = {p["retrieval_mode"] for p in results if "retrieval_mode" in p}
    data = {
        "results": results,
        "total_results": len(results),
        "objects": objects,
        "total_objects": len(objects),
        "search_scope": search_scope,
        "detection_seconds": detection_seconds,
        "model": model,
        "requested_mode": mode,
        "mode": "mixed" if len(modes) > 1 else next(iter(modes), None),
        "source": source,
        "text": text,
        "image_url": image_url,
        "category": category,
        "color": color,
        "gender": gender
    }

    if image is not None:

        data["image_width"] = image.width
        data["image_height"] = image.height

        if include_preview:

            data["query_image"] = create_preview(image)

    data["response_seconds"] = round(
        time.perf_counter() - start,
        4
    )

    return data


@app.get("/api/search-options", dependencies=[Depends(get_current_user)])
def search_options(request: Request):
    metadata = request.app.state.resnet_engine.metadata

    comparison = []
    for model in ("resnet50", "clip"):
        path = EVALUATION_DIR / model / "evaluation" / "metrics.json"
        if path.is_file():
            comparison.append(json.loads(path.read_text(encoding="utf-8")))

    return {
        "comparison": comparison,
        "categories": sorted(metadata["category"].dropna().unique().tolist()),
        "colors": sorted(metadata["color"].dropna().unique().tolist()),
        "genders": sorted(metadata["gender"].dropna().unique().tolist()),
    }


# Render HTML page
def render_page(
    request: Request,
    status_code: int = 200,
    **data
):
    context = {
        **search_options(request),
        "results": [],
        "total_results": 0,
        "objects": [],
        "total_objects": 0,
        "query_image": None,
        "response_seconds": None,
        "detection_seconds": None,
        "search_scope": None,
        "error": None,
        "model": "resnet50",
        "mode": "hnsw",
        "source": "local",
        "text": "",
        "image_url": "",
        "category": "",
        "color": "",
        "gender": ""
    }

    context.update(data)

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context=context,
        status_code=status_code
    )


# Homepage
@app.get("/", response_class=HTMLResponse, dependencies=[Depends(get_current_user)])
def home(request: Request):

    return render_page(request)


# HTML search endpoint
@app.post("/search", response_class=HTMLResponse, dependencies=[Depends(get_current_user)])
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
    source: str = Form("local"),
    auto_detect: bool = Form(True)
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
            request=request,
            file=file,
            auto_detect=auto_detect,
            **settings
        )

        return render_page(
            request, initial_result=data
        )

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
@app.post("/api/search", dependencies=[Depends(get_current_user)])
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
    source: str = Form("local"),
    auto_detect: bool = Form(True)
):

    try:

        return search_products(
            request=request,
            file=file,
            image_url=image_url,
            text=text,
            model=model,
            mode=mode,
            category=category,
            color=color,
            gender=gender,
            source=source,
            include_preview=True,
            auto_detect=auto_detect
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


# Detection-only endpoint
@app.post("/api/detect", dependencies=[Depends(get_current_user)])
def detect_products(
    request: Request,
    file: UploadFile | None = File(None),
    image_url: str = Form("")
):

    start = time.perf_counter()

    try:

        image = read_query_image(
            file, image_url
        )

        if image is None:

            raise ValueError("Provide an image.")

        objects = get_detected_objects(
            request, image
        )

        for obj in objects:

            cropped_image = image.crop(
                tuple(obj["box"])
            )

            obj["cropped_image"] = create_preview(
                cropped_image
            )

        return {
            "objects": objects,
            "total_objects": len(objects),
            "image_width": image.width,
            "image_height": image.height,
            "query_image": create_preview(image),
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


# Generate Grad-CAM explanation for a retrieved product
@app.post("/api/explain", dependencies=[Depends(get_current_user)])
def explain_product(
    request: Request,
    product_id: str = Form(...),
    file: UploadFile | None = File(None),
    image_url: str = Form(""),
    x1: int | None = Form(None),
    y1: int | None = Form(None),
    x2: int | None = Form(None),
    y2: int | None = Form(None)
):

    try:

        # Load original query image
        image = read_query_image(
            file, image_url
        )

        if image is None:

            raise ValueError(
                "Provide a query image."
            )

        # Crop the detected object when coordinates are provided
        coordinates = (x1, y1, x2, y2)

        if any(
            value is not None
            for value in coordinates
        ):

            if any(
                value is None
                for value in coordinates
            ):

                raise ValueError(
                    "Incomplete bounding box."
                )

            if not (
                0 <= x1 < x2 <= image.width
                and 0 <= y1 < y2 <= image.height
            ):

                raise ValueError(
                    "Invalid bounding box."
                )

            image = image.crop(coordinates)

        # Reuse the existing ResNet50 engine
        engine = request.app.state.resnet_engine

        # Find the vector ID for the selected product
        vector_id = next(
            (
                int(idx)
                for idx, pid in engine.product_mapping.items()
                if pid == product_id
            ),
            None
        )

        if vector_id is None:

            raise HTTPException(
                status_code=404,
                detail="Product not found."
            )

        # Retrieve the stored product embedding
        product_embedding = (
            engine.indexes["flat"].reconstruct(vector_id)
        )

        # Generate Grad-CAM heatmap
        heatmap = generate_gradcam(
            engine.extractor,
            image,
            product_embedding
        )

        return {
            "product_id": product_id,
            "model": "resnet50",
            "heatmap": (
                create_preview(heatmap)
                if heatmap is not None
                else None
            ),
            "message": (
                "Grad-CAM generated successfully."
                if heatmap is not None
                else "No positive activation heatmap available."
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
            detail="Unable to download the image."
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
