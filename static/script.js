// DOM elements and application state

const $ = (id) => document.getElementById(id);

const form = $("search-form");

let selectedFile = null;
let imageInput = "upload";
let previewURL = null;
let lastQueries = [];
let busy = false;


// Navigation between pages

document.querySelectorAll(".nav-link").forEach(button => {

    button.addEventListener("click", () => {

        document.querySelectorAll(".page").forEach(page => {
            page.hidden = page.id !== button.dataset.page;
        });

        document.querySelectorAll(".nav-link").forEach(link => {
            link.classList.toggle("active", link === button);
        });

        if (button.dataset.page === "comparison-page") {
            loadConfusionMatrix();
        }

        window.scrollTo(0, 0);
    });

});


// Search mode and input tabs

function getSearchType() {
    return form.querySelector(
        'input[name="search_type"]:checked'
    ).value;
}


function updateSearchMode() {

    const type = getSearchType();

    if (type === "combined") {
        $("model").value = "clip";
    }

    $("model").disabled = type === "combined" || busy;

    $("model-hint").textContent =
        type === "combined"
            ? "Combined search requires CLIP."
            : type === "text" && $("model").value === "resnet50"
                ? "Uses keyword-based metadata search."
                : "";

    $("index-options").hidden =
        type === "text" && $("model").value === "resnet50";

    $("upload-panel").hidden =
        type === "text" || imageInput !== "upload";

    $("url-panel").hidden =
        type === "text" || imageInput !== "url";

    $("text-panel").hidden = type === "image";

    $("object-search-options").hidden = type === "text";

    $("preview-panel").hidden =
        type === "text" ||
        !$("query-preview").getAttribute("src");

    document.querySelectorAll(".input-tab").forEach(tab => {

        const input = tab.dataset.input;

        tab.classList.toggle(
            "active",
            input === "text-panel"
                ? type !== "image"
                : type !== "text" &&
                  input === `${imageInput}-panel`
        );

    });

}


document.querySelectorAll('input[name="search_type"]')
    .forEach(radio => {
        radio.addEventListener("change", updateSearchMode);
    });


$("model").addEventListener("change", updateSearchMode);


document.querySelectorAll(".input-tab").forEach(tab => {

    tab.addEventListener("click", () => {

        if (busy) return;

        const input = tab.dataset.input;

        if (input === "text-panel") {

            if (getSearchType() !== "combined") {
                form.querySelector(
                    'input[name="search_type"][value="text"]'
                ).checked = true;
            }

        } else {

            imageInput = input === "upload-panel"
                ? "upload"
                : "url";

            if (getSearchType() !== "combined") {
                form.querySelector(
                    'input[name="search_type"][value="image"]'
                ).checked = true;
            }

            refreshPreview();
        }

        updateSearchMode();

    });

});


// Image preview

function clearPreview() {

    if (previewURL) {
        URL.revokeObjectURL(previewURL);
        previewURL = null;
    }

    $("query-preview").removeAttribute("src");
    $("detection-overlay").replaceChildren();
    $("preview-panel").hidden = true;

}


function showPreview(source) {

    clearPreview();

    if (!source) return;

    $("query-preview").src = source;
    $("preview-panel").hidden = false;

}


function refreshPreview() {

    clearPreview();

    if (imageInput === "upload" && selectedFile) {

        previewURL = URL.createObjectURL(selectedFile);

        $("query-preview").src = previewURL;
        $("preview-panel").hidden = false;

    } else if (imageInput === "url") {

        const url = $("image_url").value.trim();

        if (url) {
            try {
                const parsed = new URL(url);

                if (["http:", "https:"].includes(parsed.protocol)) {
                    showPreview(url);
                }
            } catch {
                // Invalid URLs are handled during search.
            }
        }

    }

}


// Image validation and upload

function selectImage(file) {

    if (!file) return;

    const formats = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ];

    if (!formats.includes(file.type)) {
        showError("Only JPEG, PNG and WEBP images are supported.");
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        showError("Image size must not exceed 10 MB.");
        return;
    }

    clearError();

    selectedFile = file;
    imageInput = "upload";

    $("file-name").textContent = file.name;

    refreshPreview();

}


$("file").addEventListener("change", event => {
    selectImage(event.target.files[0]);
});


$("image_url").addEventListener("change", () => {

    if (imageInput === "url") {
        refreshPreview();
    }

});


$("query-preview").addEventListener("error", () => {
    $("preview-panel").hidden = true;
});


// Drag and drop

const dropZone = $("drop-zone");

dropZone.addEventListener("dragover", event => {

    event.preventDefault();

    if (!busy) {
        dropZone.classList.add("drag-over");
    }

});


dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("drag-over");
});


dropZone.addEventListener("drop", event => {

    event.preventDefault();

    dropZone.classList.remove("drag-over");

    if (!busy) {
        selectImage(event.dataTransfer.files[0]);
    }

});


// Remove image

$("remove-image").addEventListener("click", () => {

    selectedFile = null;

    $("file").value = "";
    $("image_url").value = "";
    $("file-name").textContent = "";

    clearPreview();

});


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

    form.querySelectorAll(
        "input, select, textarea, button"
    ).forEach(element => {
        element.disabled = active;
    });

    if (!active) {
        updateSearchMode();
    }

}


// Clear previous search results

function clearResults() {

    [
        "search-summary",
        "detected-section",
        "local-section",
        "online-search-panel",
        "online-section"
    ].forEach(id => {
        $(id).hidden = true;
    });

    [
        "local-results",
        "online-results",
        "detected-objects",
        "detection-overlay",
        "search-summary"
    ].forEach(id => {
        $(id).replaceChildren();
    });

    $("result-count").textContent = "";

    lastQueries = [];

}


// Collect search settings

function getSearchSettings() {

    const type = getSearchType();

    const settings = {

        model: $("model").value,

        mode: form.querySelector(
            'input[name="mode"]:checked'
        ).value,

        category: $("category").value,

        color: $("color").value,

        gender: $("gender").value,

        text: type !== "image"
            ? $("text").value.trim()
            : "",

        file: null,

        image_url: ""

    };

    if (type !== "text") {

        if (imageInput === "upload") {
            settings.file = selectedFile;
        } else {
            settings.image_url = $("image_url").value.trim();
        }

        if (!settings.file && !settings.image_url) {
            throw new Error("Please upload an image or enter an image URL.");
        }

    }

    if (type !== "image" && !settings.text) {
        throw new Error("Please enter a text query.");
    }

    return settings;

}


// Create request form data

function createFormData(settings, source = "local") {

    const data = new FormData();

    [
        "model",
        "mode",
        "category",
        "color",
        "gender",
        "text",
        "image_url"
    ].forEach(key => {
        data.append(key, settings[key] || "");
    });

    data.append("source", source);

    if (settings.file) {
        data.append("file", settings.file);
    }

    return data;

}


// Common API request

async function postAPI(endpoint, data) {

    const response = await fetch(endpoint, {
        method: "POST",
        body: data
    });

    const result = await response.json();

    if (!response.ok) {

        throw new Error(
            typeof result.detail === "string"
                ? result.detail
                : "Unable to complete the request."
        );

    }

    return result;

}


// Create DOM elements safely

function element(tag, className = "", text = "") {

    const node = document.createElement(tag);

    if (className) {
        node.className = className;
    }

    node.textContent = text;

    return node;

}


// Validate external URLs

function safeURL(value) {

    try {

        const url = new URL(value, window.location.origin);

        return ["http:", "https:"].includes(url.protocol)
            ? url.href
            : "";

    } catch {
        return "";
    }

}


// Create product cards

function createProductCard(product, rank, online = false) {

    const card = element("article", "product-card");

    card.append(
        element("span", "rank", `#${rank}`)
    );

    const image = element("img", "product-image");

    const imageURL = safeURL(product.image_url || "");

    if (product.image_url && imageURL) {
        image.src = imageURL;
    }

    image.alt = product.product_name || "Product image";
    image.loading = "lazy";

    card.append(image);

    const details = element("div", "product-details");

    details.append(
        element(
            "h3",
            "",
            product.product_name || "Unnamed product"
        )
    );

    if (online) {

        details.append(
            element(
                "p",
                "product-source",
                product.source || "Online store"
            )
        );

        details.append(
            element(
                "p",
                "product-price",
                product.price != null
                    ? String(product.price)
                    : "Price unavailable"
            )
        );

        const url = safeURL(product.product_url || "");

        if (product.product_url && url) {

            const link = element(
                "a",
                "product-link",
                "View Product"
            );

            link.href = url;
            link.target = "_blank";
            link.rel = "noopener noreferrer";

            details.append(link);

        }

    } else {

        details.append(
            element(
                "p",
                "category",
                product.category || "Unknown category"
            )
        );

        const score =
            product.similarity_score ?? product.text_score;

        if (typeof score === "number") {

            const similarity = element("div", "similarity");

            similarity.append(
                element(
                    "span",
                    "",
                    product.text_score !== undefined
                        ? "Text Score"
                        : "Similarity Score"
                ),
                element("strong", "", score.toFixed(4))
            );

            details.append(similarity);

            const track = element("div", "score-track");
            const fill = element("div", "score-fill");

            fill.style.width =
                `${Math.max(0, Math.min(100, score * 100))}%`;

            track.append(fill);
            details.append(track);

        }

        details.append(
            element(
                "span",
                "availability",
                "Available in Dataset"
            )
        );

    }

    card.append(details);

    return card;

}


// Display grouped product results

function renderResults(
    container,
    products,
    title,
    crop = "",
    seconds = null,
    online = false
) {

    const group = element("section", "result-group");

    const heading = element("div", "result-group-heading");

    if (crop) {

        const image = element("img");

        image.src = crop;
        image.alt = title;

        heading.append(image);

    }

    const description = element("div");

    description.append(
        element("h3", "", title)
    );

    const timing = seconds !== null
        ? ` | ${Number(seconds).toFixed(3)} seconds`
        : "";

    description.append(
        element(
            "p",
            "",
            `${products.length} products found${timing}`
        )
    );

    heading.append(description);
    group.append(heading);

    if (!products.length) {

        group.append(
            element(
                "p",
                "no-results",
                "No similar products found."
            )
        );

    } else {

        const grid = element("div", "results-grid");

        products.forEach((product, index) => {

            grid.append(
                createProductCard(product, index + 1, online)
            );

        });

        group.append(grid);

    }

    container.append(group);

}


// Search summary

function renderSummary(settings, seconds, count, objects = 0) {

    const summary = $("search-summary");

    summary.replaceChildren();

    const keywordSearch =
        settings.model === "resnet50" &&
        !settings.file &&
        !settings.image_url;

    const items = {

        "Query": settings.text || "Image search",

        "Model": keywordSearch
            ? "Keyword Search"
            : settings.model === "clip"
                ? "CLIP"
                : "ResNet50",

        "Index": keywordSearch
            ? "Not applicable"
            : settings.mode.toUpperCase(),

        "Filters": [
            settings.category,
            settings.color,
            settings.gender
        ].filter(Boolean).join(", ") || "None",

        "Response Time": `${seconds.toFixed(3)} s`,

        "Results": String(count)

    };

    if (objects) {
        items["Detected Objects"] = String(objects);
    }

    Object.entries(items).forEach(([label, value]) => {

        const item = element("div", "summary-item");

        item.append(
            element("span", "", label),
            element("strong", "", value)
        );

        summary.append(item);

    });

    summary.hidden = false;

}


// Normal local search

form.addEventListener("submit", async event => {

    event.preventDefault();

    if (busy) return;

    clearError();

    try {

        const settings = getSearchSettings();

        clearResults();
        refreshPreview();

        setLoading(true, "Searching similar products...");

        const result = await postAPI(
            "/api/search",
            createFormData(settings)
        );

        renderResults(
            $("local-results"),
            result.results,
            "Similar Products",
            "",
            result.response_seconds
        );

        renderSummary(
            settings,
            result.response_seconds,
            result.total_results
        );

        $("result-count").textContent =
            `${result.total_results} products`;

        $("local-section").hidden = false;

        lastQueries = [{
            settings,
            title: "Online Matches",
            crop: ""
        }];

        $("online-search-panel").hidden = false;

    } catch (error) {

        showError(error.message);

    } finally {

        setLoading(false);

    }

});


// Display detection bounding boxes

function drawBoundingBoxes(detection) {

    const overlay = $("detection-overlay");

    overlay.replaceChildren();

    const width = detection.image_width;
    const height = detection.image_height;

    detection.objects.forEach(object => {

        const [x1, y1, x2, y2] = object.box;

        const box = element("div", "detection-box");

        box.style.left = `${x1 / width * 100}%`;
        box.style.top = `${y1 / height * 100}%`;

        box.style.width = `${(x2 - x1) / width * 100}%`;
        box.style.height = `${(y2 - y1) / height * 100}%`;

        box.append(
            element(
                "span",
                "detection-label",
                `${object.object_id}. ${object.label}`
            )
        );

        overlay.append(box);

    });

}


// Display detected product crops

function renderDetectedObjects(objects) {

    const container = $("detected-objects");

    container.replaceChildren();

    objects.forEach(object => {

        const card = element("article", "detected-card");

        const image = element("img");

        image.src = object.cropped_image;
        image.alt = object.label;

        card.append(
            image,
            element(
                "h3",
                "",
                `${object.object_id}. ${object.label}`
            ),
            element(
                "p",
                "",
                `Detection score: ${object.detection_confidence.toFixed(3)}`
            )
        );

        container.append(card);

    });

    $("detected-section").hidden = false;

}


// Detect and search ALL individual objects

$("detect-button").addEventListener("click", async () => {

    if (busy) return;

    clearError();

    try {

        const settings = getSearchSettings();

        if (!settings.file && !settings.image_url) {
            throw new Error("Please provide an image for detection.");
        }

        clearResults();

        setLoading(true, "Detecting products in your image...");

        const start = performance.now();

        const data = new FormData();

        if (settings.file) {
            data.append("file", settings.file);
        } else {
            data.append("image_url", settings.image_url);
        }

        // Detect and crop individual products
        const detection = await postAPI("/api/detect", data);

        showPreview(detection.query_image);

        drawBoundingBoxes(detection);

        if (!detection.objects.length) {

            throw new Error(
                "No products detected. Try normal image search."
            );

        }

        renderDetectedObjects(detection.objects);

        let totalResults = 0;
        const failedObjects = [];

        $("local-section").hidden = false;

        // Retrieve Top-5 results for every detected object
        for (const [index, object] of detection.objects.entries()) {

            const title =
                `Object ${object.object_id}: ${object.label}`;

            $("loading-text").textContent =
                `Searching object ${index + 1} of ` +
                `${detection.objects.length}: ${object.label}`;

            try {

                // Convert the cropped image into an uploaded file
                const cropResponse = await fetch(
                    object.cropped_image
                );

                const blob = await cropResponse.blob();

                const cropFile = new File(
                    [blob],
                    `object_${object.object_id}.jpg`,
                    { type: "image/jpeg" }
                );

                const objectSettings = {

                    ...settings,

                    file: cropFile,

                    image_url: ""

                };

                // Search using the selected model and index
                const result = await postAPI(
                    "/api/search",
                    createFormData(objectSettings)
                );

                renderResults(
                    $("local-results"),
                    result.results,
                    title,
                    object.cropped_image,
                    result.response_seconds
                );

                totalResults += result.total_results;

                lastQueries.push({
                    settings: objectSettings,
                    title,
                    crop: object.cropped_image
                });

            } catch (error) {

                failedObjects.push(
                    `${title}: ${error.message}`
                );

                const message = element(
                    "p",
                    "error-message",
                    `${title}: Search failed.`
                );

                $("local-results").append(message);

            }

        }

        const seconds = (performance.now() - start) / 1000;

        renderSummary(
            settings,
            seconds,
            totalResults,
            detection.objects.length
        );

        $("result-count").textContent =
            `${totalResults} products across ` +
            `${detection.objects.length} detected objects`;

        $("online-search-panel").hidden =
            lastQueries.length === 0;

        if (failedObjects.length) {
            showError(failedObjects.join(" | "));
        }

    } catch (error) {

        showError(error.message);

    } finally {

        setLoading(false);

    }

});


// External online product search

$("online-button").addEventListener("click", async () => {

    if (busy || !lastQueries.length) return;

    const confirmed = window.confirm(

        `Search online for ${lastQueries.length} query group(s)? ` +
        "This sends your query images or text to an external " +
        "provider and may consume API credits."

    );

    if (!confirmed) return;

    clearError();

    $("online-results").replaceChildren();
    $("online-section").hidden = false;

    setLoading(true, "Searching online products...");

    const errors = [];

    try {

        for (const [index, query] of lastQueries.entries()) {

            $("loading-text").textContent =
                `Searching online: ${index + 1} of ` +
                `${lastQueries.length}`;

            try {

                const result = await postAPI(
                    "/api/search",
                    createFormData(query.settings, "online")
                );

                renderResults(
                    $("online-results"),
                    result.results,
                    query.title,
                    query.crop,
                    result.response_seconds,
                    true
                );

            } catch (error) {

                errors.push(
                    `${query.title}: ${error.message}`
                );

                $("online-results").append(
                    element(
                        "p",
                        "error-message",
                        `${query.title}: Online search failed.`
                    )
                );

            }

        }

        if (errors.length) {
            showError(errors.join(" | "));
        }

    } finally {

        setLoading(false);

    }

});


// Model comparison confusion matrices

function loadConfusionMatrix() {

    const model = $("matrix-model").value;
    const index = $("matrix-index").value;

    const image = $("confusion-matrix");

    image.hidden = true;

    $("matrix-message").textContent =
        "Loading confusion matrix...";

    $("matrix-message").hidden = false;

    image.onload = () => {

        image.hidden = false;
        $("matrix-message").hidden = true;

    };

    image.onerror = () => {

        image.hidden = true;

        $("matrix-message").textContent =
            "Confusion matrix image is not available.";

    };

    image.src =
        `/static/matrices/${model}_${index}.png`;

}


$("matrix-model").addEventListener(
    "change",
    loadConfusionMatrix
);

$("matrix-index").addEventListener(
    "change",
    loadConfusionMatrix
);


// Reset the application

$("reset-button").addEventListener("click", () => {

    if (busy) return;

    form.reset();

    selectedFile = null;
    imageInput = "upload";

    $("file-name").textContent = "";

    clearPreview();
    clearResults();
    clearError();

    updateSearchMode();

});


// Initialize frontend

updateSearchMode();