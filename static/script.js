// Application state
const $ = id => document.getElementById(id);
const form = $("search-form");

let selectedFile = null;
let imageInput = "upload";
let previewURL = null;
let busy = false;

// Create HTML elements safely
function element(tag, className = "", text = "") {
    const node = document.createElement(tag);
    node.className = className;
    node.textContent = text;
    return node;
}

function getSearchType() {
    return form.querySelector('[name="search_type"]:checked').value;
}

// Page navigation
document.querySelectorAll(".nav-link").forEach(button => {
    button.onclick = () => {
        document.querySelectorAll(".page").forEach(page => {
            page.hidden = page.id !== button.dataset.page;
        });
        document.querySelectorAll(".nav-link").forEach(link => {
            link.classList.toggle("active", link === button);
        });
        if (button.dataset.page === "comparison-page") loadConfusionMatrix();
        window.scrollTo(0, 0);
    };
});

// Search mode management
function updateSearchMode() {
    const type = getSearchType();
    const online = $("source").value === "online";

    if (type === "combined") $("model").value = "clip";

    const keyword = type === "text" && $("model").value === "resnet50";

    $("model-options").hidden = online;
    $("filter-options").hidden = online;
    $("online-note").hidden = !online;
    $("model").disabled = busy || online || type === "combined";

    $("model-hint").textContent = type === "combined"
        ? "Combined search requires CLIP."
        : keyword ? "Uses keyword-based metadata search." : "";

    $("index-options").hidden = online || keyword;
    $("upload-panel").hidden = type === "text" || imageInput !== "upload";
    $("url-panel").hidden = type === "text" || imageInput !== "url";
    $("text-panel").hidden = type === "image";
    $("object-search-options").hidden = online || type === "text";
    $("preview-panel").hidden = type === "text" ||
        !$("query-preview").getAttribute("src");

    document.querySelectorAll(".input-tab").forEach(tab => {
        const active = tab.dataset.input === "text-panel"
            ? type !== "image"
            : type !== "text" && tab.dataset.input === imageInput + "-panel";
        tab.classList.toggle("active", active);
    });
}

document.querySelectorAll('[name="search_type"]').forEach(radio => {
    radio.onchange = () => {
        clearResults();
        refreshPreview();
        updateSearchMode();
    };
});

$("source").onchange = updateSearchMode;
$("model").onchange = updateSearchMode;

// Input tabs
document.querySelectorAll(".input-tab").forEach(tab => {
    tab.onclick = () => {
        if (busy) return;

        const textTab = tab.dataset.input === "text-panel";

        if (!textTab) {
            imageInput = tab.dataset.input === "upload-panel"
                ? "upload" : "url";
        }

        if (getSearchType() !== "combined") {
            const type = textTab ? "text" : "image";
            form.querySelector(
                `[name="search_type"][value="${type}"]`
            ).checked = true;
        }

        clearResults();
        refreshPreview();
        updateSearchMode();
    };
});

// Searchable categories
const category = $("category");

const categories = Array.from(category.options, option => ({
    value: option.value,
    label: option.textContent.trim()
}));

function filterCategories() {
    const query = $("category-search").value.trim().toLowerCase();
    const selected = category.value;

    const matches = categories.filter(option =>
        option.value && option.label.toLowerCase().includes(query)
    );

    const visible = categories.filter(option =>
        !option.value || option.value === selected || matches.includes(option)
    );

    category.replaceChildren(
        ...visible.map(option => new Option(option.label, option.value))
    );

    category.value = selected;
    $("category-message").textContent =
        query && !matches.length ? "No matching categories." : "";
}

$("category-search").oninput = filterCategories;

// Image preview
function clearPreview() {
    if (previewURL) URL.revokeObjectURL(previewURL);
    previewURL = null;

    $("query-preview").removeAttribute("src");
    $("detection-overlay").replaceChildren();
    $("preview-panel").hidden = true;
}

function refreshPreview() {
    clearPreview();

    if (getSearchType() !== "text" &&
        imageInput === "upload" && selectedFile) {

        previewURL = URL.createObjectURL(selectedFile);
        $("query-preview").src = previewURL;
        $("preview-panel").hidden = false;
    }
}

// Image validation
function selectImage(file) {
    if (!file || busy) return;

    selectedFile = null;
    $("file-name").textContent = "";
    clearResults();
    clearPreview();

    if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
        return showError("Only JPEG, PNG and WEBP images are supported.");
    }

    if (!file.size || file.size > 10 * 1024 * 1024) {
        return showError("Image must be non-empty and no larger than 10 MB.");
    }

    selectedFile = file;
    imageInput = "upload";
    $("file-name").textContent = file.name;

    clearError();
    refreshPreview();
    updateSearchMode();
}

$("file").onchange = event => selectImage(event.target.files[0]);

$("image_url").onchange = () => {
    clearResults();
    refreshPreview();
};

$("query-preview").onerror = () => {
    $("preview-panel").hidden = true;
};

// Drag and drop
const dropZone = $("drop-zone");

dropZone.ondragover = event => {
    event.preventDefault();
    if (!busy) dropZone.classList.add("drag-over");
};

dropZone.ondragleave = () => {
    dropZone.classList.remove("drag-over");
};

dropZone.ondrop = event => {
    event.preventDefault();
    dropZone.classList.remove("drag-over");
    selectImage(event.dataTransfer.files[0]);
};

$("remove-image").onclick = () => {
    selectedFile = null;
    $("file").value = "";
    $("image_url").value = "";
    $("file-name").textContent = "";

    clearResults();
    clearPreview();
    clearError();
};

// Loading and error handling
function showError(message) {
    $("error-message").textContent = message;
    $("error-message").hidden = false;
}

function clearError() {
    $("error-message").textContent = "";
    $("error-message").hidden = true;
}

function setLoading(active, message = "") {
    busy = active;
    $("loading-message").hidden = !active;
    $("loading-text").textContent = message;

    form.querySelectorAll("input, select, textarea, button")
        .forEach(control => {
            control.disabled = active;
        });

    if (!active) updateSearchMode();
}

function clearResults() {
    [
        "search-summary",
        "detected-section",
        "local-section",
        "online-section"
    ].forEach(id => $(id).hidden = true);

    [
        "search-summary",
        "detected-objects",
        "local-results",
        "online-results",
        "detection-overlay"
    ].forEach(id => $(id).replaceChildren());

    $("result-count").textContent = "";
}

// Collect search parameters
function getSearchSettings() {
    const type = getSearchType();
    const online = $("source").value === "online";

    const settings = {
        source: $("source").value,
        model: $("model").value,
        mode: form.querySelector('[name="mode"]:checked').value,
        category: online ? "" : $("category").value,
        color: online ? "" : $("color").value,
        gender: online ? "" : $("gender").value,
        text: type !== "image" ? $("text").value.trim() : "",
        file: type !== "text" && imageInput === "upload"
            ? selectedFile : null,
        image_url: type !== "text" && imageInput === "url"
            ? $("image_url").value.trim() : ""
    };

    if (type !== "text" && !settings.file && !settings.image_url) {
        throw new Error("Please upload an image or enter an image URL.");
    }

    if (type !== "image" && !settings.text) {
        throw new Error("Please enter a text query.");
    }

    if (settings.image_url) {
        try {
            const url = new URL(settings.image_url);
            if (!["http:", "https:"].includes(url.protocol)) {
                throw new Error();
            }
        } catch {
            throw new Error("Enter a valid HTTP or HTTPS image URL.");
        }
    }

    return settings;
}

// API communication
function createFormData(settings) {
    const data = new FormData();

    for (const [key, value] of Object.entries(settings)) {
        if (value !== null) data.append(key, value);
    }

    data.append("auto_detect", String(settings.source === "local"));
    return data;
}

async function postAPI(endpoint, data) {
    const response = await fetch(endpoint, {
        method: "POST",
        body: data
    });

    const result = await response.json().catch(() => null);

    if (!result) {
        throw new Error("The server returned an invalid response.");
    }

    if (!response.ok) {
        throw new Error(
            typeof result.detail === "string"
                ? result.detail : "Unable to complete the request."
        );
    }

    return result;
}

function safeURL(value) {
    if (!value) return "";

    try {
        const url = new URL(value, window.location.origin);
        return ["http:", "https:"].includes(url.protocol) ? url.href : "";
    } catch {
        return "";
    }
}

function isPreview(value) {
    return typeof value === "string" &&
        /^data:image\/(jpeg|png|webp);base64,/.test(value);
}

function productImage(source, alt) {
    const image = element("img", "product-image");
    const url = safeURL(source);

    if (url) image.src = url;

    image.alt = alt;
    image.loading = "lazy";
    return image;
}

// Product cards
function createProductCard(product, rank, settings, box) {
    const card = element("article", "product-card");
    const name = product.product_name || "Unnamed product";
    const details = element("div", "product-details");

    card.append(
        element("span", "rank", "#" + rank),
        productImage(product.image_url, name),
        details
    );
    details.append(element("h3", "", name));

    // Online product details
    if (settings.source === "online") {
        details.append(
            element("p", "product-source", product.source || "Online store"),
            element("p", "product-price", String(product.price ?? "Price unavailable"))
        );

        const url = safeURL(product.product_url);

        if (url) {
            const link = element("a", "product-link", "View Product");
            link.href = url;
            link.target = "_blank";
            link.rel = "noopener noreferrer";
            details.append(link);
        }

        return card;
    }

    // Local product details
    details.append(
        element("p", "category", product.category || "Unknown category")
    );

    const score = product.similarity_score ?? product.text_score;

    if (Number.isFinite(score)) {
        const similarity = element("div", "similarity");

        similarity.append(
            element("span", "", product.text_score != null
                ? "Text Score" : "Similarity Score"),
            element("strong", "", score.toFixed(4))
        );

        const track = element("div", "score-track");
        const fill = element("div", "score-fill");

        fill.style.width =
            Math.max(0, Math.min(100, score * 100)) + "%";

        track.append(fill);
        details.append(similarity, track);
    }

    // Similarity explainability
    const explanation = element("details", "score-details");
    explanation.append(element("summary", "", "Why this match?"));

    for (const [label, key] of [
        ["Cosine similarity", "cosine_similarity"],
        ["Image similarity", "image_similarity"],
        ["Text similarity", "text_similarity"],
        ["Color similarity", "color_similarity"]
    ]) {
        if (Number.isFinite(product[key])) {
            explanation.append(
                element("p", "", label + ": " + product[key].toFixed(4))
            );
        }
    }

    if (Number.isFinite(product.text_score)) {
        explanation.append(
            element("p", "", "Keyword matching uses name, category and description.")
        );
    }

    if (product.retrieval_mode) {
        explanation.append(
            element("p", "", "Retrieved with " + product.retrieval_mode.toUpperCase())
        );
    }

    if (settings.model === "resnet50" &&
        Number.isFinite(product.color_similarity)) {

        explanation.append(
            element("p", "", "Ranking: 80% cosine + 20% color similarity.")
        );
    }

    if (settings.model === "clip" && Number.isFinite(product.text_similarity) &&
        Number.isFinite(product.image_similarity)) {

        explanation.append(
            element("p", "", "Ranking combines normalized image and text embeddings.")
        );
    }

    if (explanation.children.length > 1) details.append(explanation);

    // Grad-CAM for ResNet50 image retrieval
    if (settings.model === "resnet50" &&
        (settings.file || settings.image_url) &&
        product.product_id != null) {

        addHeatmapButton(details, settings, product.product_id, box);
    }

    details.append(element("span", "availability", "Available in Dataset"));
    return card;
}

// Group results by detected object
function renderResults(container, products, title, settings, object = null) {
    const section = element("section", "result-group");
    const heading = element("div", "result-group-heading");

    if (isPreview(object?.cropped_image)) {
        const image = element("img");
        image.src = object.cropped_image;
        image.alt = title;
        heading.append(image);
    }

    const description = element("div");

    description.append(
        element("h3", "", title),
        element("p", "", products.length === 1 ? "1 product found" : products.length + " products found")
    );

    heading.append(description);
    section.append(heading);

    if (!products.length) {
        section.append(
            element("p", "no-results", "No sufficiently similar products found.")
        );
    } else {
        const grid = element("div", "results-grid");

        products.forEach((product, index) => {
            grid.append(
                createProductCard(product, index + 1, settings, object?.box)
            );
        });

        section.append(grid);
    }

    container.append(section);
}

// Detected objects and bounding boxes
function renderDetectedObjects(result) {
    const {
        objects,
        image_width: width,
        image_height: height
    } = result;

    for (const object of objects) {
        const label = object.object_id + ". " + object.label;
        const card = element("article", "detected-card");

        if (isPreview(object.cropped_image)) {
            const image = element("img");
            image.src = object.cropped_image;
            image.alt = label;
            card.append(image);
        }

        card.append(element("h3", "", label));

        if (Number.isFinite(object.detection_confidence)) {
            const dino = object.original_label || object.label;
            let scores = "DINO (" + dino + ") confidence " +
                object.detection_confidence.toFixed(4);
            if (Number.isFinite(object.clip_similarity)) {
                scores += " · CLIP (" + object.label + ") cosine " +
                    object.clip_similarity.toFixed(4);
            }
            card.append(element("p", "", scores));
        }

        $("detected-objects").append(card);

        if (!width || !height || !Array.isArray(object.box)) continue;

        const [x1, y1, x2, y2] = object.box;
        const box = element("div", "detection-box");

        Object.assign(box.style, {
            left: x1 / width * 100 + "%",
            top: y1 / height * 100 + "%",
            width: (x2 - x1) / width * 100 + "%",
            height: (y2 - y1) / height * 100 + "%"
        });

        box.append(element("span", "detection-label", label));
        $("detection-overlay").append(box);
    }

    $("detected-section").hidden = false;
}

// Search summary
function renderSummary(settings, result, objectCount) {
    const online = settings.source === "online";
    const keyword = settings.model === "resnet50" && result.search_scope === "text";

    const items = {
        "Query": settings.text || "Image search",
        "Source": online ? "Online" : "Local catalogue",
        "Model": online ? "External search"
            : keyword ? "Keyword Search"
            : settings.model === "clip" ? "CLIP" : "ResNet50",
        "Index": online || keyword
            ? "Not applicable" : result.mode?.toUpperCase() || "No results",
        "Filters": [settings.category, settings.color, settings.gender]
            .filter(Boolean).join(", ") || "None",
        "Response Time": Number.isFinite(result.response_seconds)
            ? result.response_seconds.toFixed(3) + " s" : "Unavailable",
        "Results": String(result.total_results)
    };

    if (objectCount) items["Detected Objects"] = String(objectCount);

    for (const [label, value] of Object.entries(items)) {
        const item = element("div", "summary-item");

        item.append(
            element("span", "", label),
            element("strong", "", value)
        );

        $("search-summary").append(item);
    }

    $("search-summary").hidden = false;
}

function showResults(settings, result) {
    if (isPreview(result.query_image)) {
        clearPreview();
        $("query-preview").src = result.query_image;
        $("preview-panel").hidden = false;
    }

    const online = settings.source === "online";

    const objects = !online && result.search_scope === "objects"
        ? result.objects || [] : [];

    if (online) {
        renderResults(
            $("online-results"), result.results || [],
            "Online Matches", settings
        );
        $("online-section").hidden = false;

    } else {
        if (objects.length) {
            renderDetectedObjects(result);

            objects.forEach(object => {
                renderResults(
                    $("local-results"),
                    object.results || [],
                    "Object " + object.object_id + ": " + object.label,
                    settings,
                    object
                );
            });

        } else {
            renderResults(
                $("local-results"), result.results || [],
                "Similar Products", settings
            );
        }

        $("local-section").hidden = false;
    }

    renderSummary(settings, result, objects.length);

    const productCount = result.total_results === 1 ? "1 product" : result.total_results + " products";
    const objectCount = objects.length === 1 ? "1 detected object" : objects.length + " detected objects";
    $("result-count").textContent = productCount + (objects.length ? " across " + objectCount : "");

}

// Main search
form.onsubmit = async event => {
    event.preventDefault();
    if (busy) return;

    clearError();

    try {
        const settings = getSearchSettings();

        clearResults();
        refreshPreview();

        setLoading(true, settings.source === "online"
            ? "Searching online..." : "Searching similar products...");

        // One request for detection and retrieval
        const result = await postAPI("/api/search", createFormData(settings));

        showResults(settings, result);
    } catch (error) {
        showError(error.message);
    } finally {
        setLoading(false);
    }
};

// Generate Grad-CAM on demand
function addHeatmapButton(details, settings, productId, box) {
    const button = element("button", "secondary-button", "Show Grad-CAM");
    button.type = "button";

    const output = element("div", "heatmap-output");
    output.setAttribute("role", "status");

    let loaded = false;

    button.onclick = async () => {
        if (busy) return;

        if (loaded) {
            output.hidden = !output.hidden;
            button.textContent = output.hidden ? "Show Grad-CAM" : "Hide Grad-CAM";
            return;
        }

        setLoading(true, "Generating explanation...");
        output.hidden = false;
        output.textContent = "Generating explanation...";

        try {
            const data = new FormData();
            data.append("product_id", String(productId));

            // Original query image
            if (settings.file) {
                data.append("file", settings.file);
            } else {
                data.append("image_url", settings.image_url);
            }

            // Coordinates of the corresponding detected object
            if (box) {
                ["x1", "y1", "x2", "y2"].forEach((key, index) => {
                    data.append(key, String(box[index]));
                });
            }

            const result = await postAPI("/api/explain", data);

            if (!isPreview(result.heatmap)) {
                throw new Error(result.message || "Explanation unavailable.");
            }

            const image = element("img", "product-image");
            image.src = result.heatmap;
            image.alt = "Grad-CAM similarity heatmap";

            output.replaceChildren(
                image,
                element("small", "",
                    "Highlighted regions contributed to the similarity explanation.")
            );

            button.textContent = "Hide Grad-CAM";
            loaded = true;

        } catch (error) {
            output.textContent = error.message;
        } finally {
            setLoading(false);
        }
    };

    details.append(button, output);
}

// Confusion matrix
function loadConfusionMatrix() {
    const image = $("confusion-matrix");
    const message = $("matrix-message");

    image.hidden = true;
    message.hidden = false;
    message.textContent = "Loading confusion matrix...";

    image.onload = () => {
        image.hidden = false;
        message.hidden = true;
    };

    image.onerror = () => {
        image.hidden = true;
        message.textContent = "Confusion matrix image is not available.";
    };

    image.src = "/static/matrices/" +
        $("matrix-model").value + "_" +
        $("matrix-index").value + ".png";
}

$("matrix-model").onchange = loadConfusionMatrix;
$("matrix-index").onchange = loadConfusionMatrix;

// Reset application
$("reset-button").onclick = () => {
    if (busy) return;

    form.reset();
    $("category-search").value = "";
    category.value = "";
    filterCategories();

    selectedFile = null;
    imageInput = "upload";
    $("file-name").textContent = "";

    clearPreview();
    clearResults();
    clearError();
    updateSearchMode();
};

// Initialize application
updateSearchMode();
if ($("initial-result")) {
    const result = JSON.parse($("initial-result").textContent);
    showResults(result, result);
}
