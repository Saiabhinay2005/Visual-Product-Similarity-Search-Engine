
import { useEffect, useRef, useState } from "react";
import Sidebar from "../components/Sidebar";
import api from "../api/axios";
import { useAuth } from "../context/AuthContext";

const modeNames = { flat: "Flat", hnsw: "HNSW", mixed: "Mixed" };
const emptyFilters = { category: "", color: "", gender: "" };
const multipart = { headers: { "Content-Type": "multipart/form-data" } };

function Home({ options, optionsError }) {
    const { setUser } = useAuth();
    const [filters, setFilters] = useState(emptyFilters);
    const [source, setSource] = useState("local");
    const online = source === "online";
    const [queryType, setQueryType] = useState("image");
    const [model, setModel] = useState("resnet50");
    const [text, setText] = useState("");
    const usesImage = queryType !== "text";
    const usesText = queryType !== "image";
    const keyword = !online && queryType === "text" && model === "resnet50";
    const [searchMode, setSearchMode] = useState("hnsw");
    const [searchType, setSearchType] = useState("upload");
    const [selectedImage, setSelectedImage] = useState(null);
    const [preview, setPreview] = useState(null);
    const [imageUrl, setImageUrl] = useState("");
    const [urlPreview, setUrlPreview] = useState("");
    const [urlError, setUrlError] = useState("");
    const [error, setError] = useState("");
    const [summary, setSummary] = useState(null);
    const objects = summary?.search_scope === "objects" ? summary.objects ?? [] : [];
    const groups = objects.length ? objects : [summary];
    const total = summary?.results?.length ?? 0;
    const [loading, setLoading] = useState(false);

    // Selected product details
    const [selectedGroup, setSelectedGroup] = useState(0);
    const results = groups[selectedGroup]?.results ?? [];
    const [selectedProductIndex, setSelectedProductIndex] = useState(null);
    const productDetailsRef = useRef(null);
    const [heatmaps, setHeatmaps] = useState({});
    const [explaining, setExplaining] = useState(false);
    const [dragging, setDragging] = useState(false);

    useEffect(() => {
        return () => {
            if (preview) URL.revokeObjectURL(preview);
        };
    }, [preview]);

    // Scroll to product details whenever a product is selected
    useEffect(() => {
        if (selectedProductIndex !== null) {
            productDetailsRef.current?.scrollIntoView({
                behavior: "smooth",
                block: "start",
            });
        }
    }, [selectedProductIndex, selectedGroup]);

    const clearResults = () => {
        setSummary(null);
        setError("");
        setHeatmaps({});
        setSelectedGroup(0);
        setSelectedProductIndex(null);
    };

    const selectImage = file => {
        if (!file) return;
        clearImage();
        setUrlError("");

        if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
            setError("Please select a JPG, PNG or WEBP image.");
            return;
        }

        if (!file.size || file.size > 10 * 1024 * 1024) {
            setError("Image must be non-empty and no larger than 10 MB.");
            return;
        }

        setSelectedImage(file);
        setPreview(URL.createObjectURL(file));
        setImageUrl("");
        setUrlPreview("");
        setError("");
    };

    const clearImage = () => {
        setUrlError("");
        setSelectedImage(null);
        setPreview(null);
        clearResults();
    };

    const handleUrlChange = (value) => {
        setImageUrl(value);
        setUrlPreview("");
        setUrlError("");
        clearResults();
    };

    const validateUrl = () => {
        try {
            const parsedUrl = new URL(imageUrl.trim());

            if (!["http:", "https:"].includes(parsedUrl.protocol)) {
                throw new Error("Invalid URL");
            }

            setUrlError("");
            return true;
        } catch {
            setUrlError("Please enter a valid HTTP or HTTPS image URL.");
            setUrlPreview("");
            return false;
        }
    };

    const handleUrlPreview = () => {
        setError("");
        if (!validateUrl()) return;
        setUrlPreview(imageUrl.trim());
        setSelectedImage(null);
        setPreview(null);
    };

    const clearUrl = () => {
        setImageUrl("");
        setUrlPreview("");
        setUrlError("");
        clearResults();
    };

    const resetSearch = () => {
        clearImage();
        setImageUrl("");
        setUrlPreview("");
        setUrlError("");
        setText("");
        setFilters(emptyFilters);
        setSource("local");
        setQueryType("image");
        setSearchType("upload");
        setModel("resnet50");
        setSearchMode("hnsw");
    };

    // Backend visual search
    const handleSearch = async () => {
        if (busy) return;
        if (usesImage && !(searchType === "upload" ? selectedImage : imageUrl.trim())) {
            setError("Please upload an image or enter an image URL.");
            return;
        }
        if (usesText && !text.trim()) {
            setError("Please enter a text query.");
            return;
        }
        const url = usesImage && searchType === "url" ? imageUrl.trim() : "";
        if (url && !validateUrl()) return;

        setLoading(true);
        clearResults();

        try {
            const formData = new FormData();

            const fields = {
                source, auto_detect: String(!online), model, mode: searchMode,
                ...(online ? emptyFilters : filters), text: usesText ? text.trim() : "", image_url: url,
            };
            for (const [key, value] of Object.entries(fields)) formData.append(key, value);
            if (usesImage && searchType === "upload") formData.append("file", selectedImage);

            const response = await api.post("/api/search", formData, multipart);

            const { results, objects } = response.data;
            setSummary({ ...response.data, keyword });

            if (!results?.length && !objects?.length) {
                setError(online ? "No online products found." : "No products found. Try another query or adjust the filters.");
            }
        } catch (err) {
            if (err.response?.status === 401) return setUser(null);
            const detail = err.response?.data?.detail;
            setError(typeof detail === "string" ? detail :
                detail?.[0]?.msg || "Unable to search for similar products. Please try again.");
        } finally {
            setLoading(false);
        }
    };

    const toggleHeatmap = async (groupIndex, index) => {
        const matchKey = `${groupIndex}-${index}`;
        const explanation = heatmaps[matchKey];
        if (explaining) return;
        if (explanation?.heatmap) {
            setHeatmaps({ ...heatmaps, [matchKey]: { ...explanation, hidden: !explanation.hidden } });
            return;
        }
        const data = new FormData();
        data.append("product_id", groups[groupIndex].results[index].product_id);
        if (searchType === "upload") data.append("file", selectedImage);
        else data.append("image_url", imageUrl.trim());
        const box = groups[groupIndex].box;
        if (box) ["x1", "y1", "x2", "y2"].forEach((key, i) => data.append(key, box[i]));

        setExplaining(true);
        try {
            const { data: result } = await api.post("/api/explain", data, multipart);
            setHeatmaps({ ...heatmaps, [matchKey]: result });
        } catch (err) {
            if (err.response?.status === 401) return setUser(null);
            const detail = err.response?.data?.detail;
            const message = typeof detail === "string" ? detail : "Explanation unavailable.";
            setHeatmaps({ ...heatmaps, [matchKey]: { message } });
        } finally {
            setExplaining(false);
        }
    };

    // Product details navigation
    const openProductDetails = (groupIndex, index) => {
        setSelectedGroup(groupIndex);
        setSelectedProductIndex(index);
    };

    const closeProductDetails = () => {
        setSelectedProductIndex(null);
    };

    const showPreviousProduct = () => {
        setSelectedProductIndex((current) =>
            current > 0 ? current - 1 : results.length - 1
        );
    };

    const showNextProduct = () => {
        setSelectedProductIndex((current) =>
            current < results.length - 1 ? current + 1 : 0
        );
    };

    const renderMatch = (product, groupIndex, index) => {
        const score = product.similarity_score ?? product.text_score;
        const key = `${groupIndex}-${index}`;
        const explanation = heatmaps[key];
        const visible = explanation?.heatmap && !explanation.hidden;
        return (
            <>
                <p className="category">{product.category || "Unknown category"}</p>
                {Number.isFinite(score) && (
                    <>
                        <div className="similarity">
                            <span>{product.text_score != null ? "Text Score" : "Similarity Score"}</span>
                            <strong>{score.toFixed(4)}</strong>
                        </div>
                        <div className="score-track">
                            <div className="score-fill" style={{ width: Math.max(0, Math.min(100, score * 100)) + "%" }} />
                        </div>
                        <details className="score-details" key={key}>
                            <summary>Why this match?</summary>
                            {[
                                ["Cosine similarity", product.cosine_similarity],
                                ["Image similarity", product.image_similarity],
                                ["Text similarity", product.text_similarity],
                                ["Color similarity", product.color_similarity],
                            ].map(([label, value]) => Number.isFinite(value) && (
                                <p key={label}>{label}: {value.toFixed(4)}</p>
                            ))}
                            {Number.isFinite(product.text_score) && <p>Keyword matching uses name, category and description.</p>}
                            {product.retrieval_mode && <p>Retrieved with {product.retrieval_mode.toUpperCase()}</p>}
                            {model === "resnet50" && Number.isFinite(product.color_similarity) &&
                                <p>Ranking: 80% cosine + 20% color similarity.</p>}
                            {model === "clip" && Number.isFinite(product.image_similarity) && Number.isFinite(product.text_similarity) &&
                                <p>Ranking combines normalized image and text embeddings.</p>}
                        </details>
                    </>
                )}
                {model === "resnet50" && usesImage && product.product_id != null && (
                    <>
                        <button type="button" className="secondary-button" onClick={() => toggleHeatmap(groupIndex, index)}>
                            {visible ? "Hide Grad-CAM" : "Show Grad-CAM"}
                        </button>
                        <div className="heatmap-output" role="status" hidden={explanation?.hidden}>
                            {visible && <>
                                <img className="product-image" src={explanation.heatmap} alt="Grad-CAM similarity heatmap" />
                                <small>Highlighted regions contributed to the similarity explanation.</small>
                            </>}
                            {explanation && !explanation.heatmap && (explanation.message || "Explanation unavailable.")}
                        </div>
                    </>
                )}
                <span className="availability">Available in Dataset</span>
            </>
        );
    };

    const handleOption = ({ target: { id, name, value } }) => {
        clearResults();
        setUrlError("");
        if (name === "search_type") {
            setQueryType(value);
            if (value === "combined") setModel("clip");
        } else if (name === "mode") setSearchMode(value);
        else if (id === "source") setSource(value);
        else if (id === "model") setModel(value);
        else setFilters({ ...filters, [id]: value });
    };

    const busy = loading || explaining;
    const { image_width: width, image_height: height } = summary ?? {};
    const image = usesImage && (summary?.query_image || (searchType === "upload" ? preview : urlPreview));
    const selected = results[selectedProductIndex];
    const count = total + (total === 1 ? " product" : " products");
    const indexLabel = online || keyword ? "Not applicable" : modeNames[summary?.mode] || "No results";

    return (
        <form id="search-form" noValidate onSubmit={event => { event.preventDefault(); handleSearch(); }}>
            <fieldset disabled={busy} className="app-layout">
                <Sidebar {...{ options, optionsError, source, queryType, model, searchMode, filters }}
                    onChange={handleOption} onReset={resetSearch} />
                <section className="main-content">
                    <div className="page-heading">
                        <h1>Find <span>Similar Products</span></h1>
                        <p>Discover visually similar products using image and text-based AI search.</p>
                    </div>
                    <section className="search-panel">
                        <div className="input-tabs">
                            {[["upload", "Upload Image"], ["url", "Image URL"], ["text", "Text Query"]].map(([key, label]) => {
                                const active = key === "text" ? usesText : usesImage && searchType === key;
                                return (
                                    <button key={key} type="button" className={active ? "input-tab active" : "input-tab"}
                                        onClick={() => {
                                            if (key !== "text") setSearchType(key);
                                            if (queryType !== "combined") setQueryType(key === "text" ? "text" : "image");
                                            clearResults();
                                            setUrlError("");
                                        }}>{label}</button>
                                );
                            })}
                        </div>
                        <div className="input-panel" hidden={!usesImage || searchType !== "upload"}>
                            <label htmlFor="file" className={dragging ? "drop-zone drag-over" : "drop-zone"}
                                onDragOver={event => { event.preventDefault(); setDragging(!busy); }}
                                onDragLeave={() => setDragging(false)}
                                onDrop={event => {
                                    event.preventDefault();
                                    setDragging(false);
                                    if (!busy) selectImage(event.dataTransfer.files[0]);
                                }}>
                                <span className="upload-icon" aria-hidden="true">⇧</span>
                                <strong>Drag and drop your image here</strong>
                                <span>or click to browse</span>
                                <small>JPEG, PNG, WEBP | Maximum 10 MB</small>
                            </label>
                            <input type="file" id="file" hidden accept="image/jpeg,image/png,image/webp"
                                onChange={event => { selectImage(event.target.files[0]); event.target.value = ""; }} />
                            <p id="file-name">{selectedImage?.name}</p>
                        </div>
                        <div className="input-panel" hidden={!usesImage || searchType !== "url"}>
                            <label htmlFor="image_url">Product Image URL</label>
                            <input id="image_url" type="url" placeholder="https://example.com/product.jpg" value={imageUrl}
                                onChange={event => handleUrlChange(event.target.value)} />
                            <small>Enter a direct URL to a product image.</small>
                            {imageUrl.trim() && !image && (
                                <button className="secondary-button" type="button" onClick={handleUrlPreview}>Preview Image</button>
                            )}
                        </div>
                        <div className="input-panel" hidden={!usesText}>
                            <label htmlFor="text">Text Query</label>
                            <textarea id="text" rows={3} placeholder="Example: Black sports shoes for men" value={text}
                                onChange={event => { setText(event.target.value); clearResults(); }}
                                onKeyDown={event => {
                                    if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); handleSearch(); }
                                }} />
                            <small>Describe the product you want to find.</small>
                        </div>
                        {image && (
                            <div id="preview-panel" className="preview-panel">
                                <div className="preview-container">
                                    <img id="query-preview" src={image} alt="Query image" onError={() => {
                                        setUrlPreview("");
                                        setUrlError("Unable to load this image.");
                                    }} />
                                    <div id="detection-overlay">
                                        {objects.map(({ object_id, label, box }) => {
                                            if (!width || !height || !Array.isArray(box)) return null;
                                            const [x1, y1, x2, y2] = box;
                                            return (
                                                <div key={object_id} className="detection-box" style={{
                                                    left: 100 * x1 / width + "%", top: 100 * y1 / height + "%",
                                                    width: 100 * (x2 - x1) / width + "%", height: 100 * (y2 - y1) / height + "%",
                                                }}>
                                                    <span className="detection-label">{object_id}. {label}</span>
                                                </div>
                                            );
                                        })}
                                    </div>
                                </div>
                                <button type="button" className="secondary-button" id="remove-image"
                                    onClick={searchType === "upload" ? clearImage : clearUrl}>Remove Image</button>
                            </div>
                        )}
                        {!online && usesImage && (
                            <div className="object-search-options">
                                <small>Local image search automatically detects products and retrieves up to five matches per object.</small>
                            </div>
                        )}
                    </section>
                    {busy && <div className="loading-message" role="status">
                        <span className="spinner" />
                        {explaining ? "Generating explanation..." : online ? "Searching online..." : "Searching similar products..."}
                    </div>}
                    {(error || urlError) && <div className="error-message" role="alert">{error || urlError}</div>}
                    {summary && (
                        <section className="search-summary">
                            {[
                                ["Query", summary.text || "Image search"],
                                ["Source", online ? "Online" : "Local catalogue"],
                                ["Model", online ? "External search" : keyword ? "Keyword Search" : model === "clip" ? "CLIP" : "ResNet50"],
                                ["Index", summary.mode && summary.mode !== summary.requested_mode ?
                                    indexLabel + " (" + modeNames[summary.requested_mode] + " requested)" : indexLabel],
                                ["Filters", online ? "None" : Object.values(filters).filter(Boolean).join(", ") || "None"],
                                ["Response Time", Number.isFinite(summary.response_seconds) ? summary.response_seconds.toFixed(3) + " s" : "Unavailable"],
                                ["Results", total],
                                ...(objects.length ? [["Detected Objects", objects.length]] : []),
                            ].map(([label, value]) => (
                                <div className="summary-item" key={label}><span>{label}</span><strong>{value}</strong></div>
                            ))}
                        </section>
                    )}
                    {objects.length > 0 && (
                        <section className="detected-section">
                            <h2>Detected Products</h2>
                            <div className="detected-grid">
                                {objects.map(obj => (
                                    <article className="detected-card" key={obj.object_id}>
                                        {obj.cropped_image && <img src={obj.cropped_image} alt={obj.label} />}
                                        <h3>{obj.object_id}. {obj.label}</h3>
                                        {Number.isFinite(obj.detection_confidence) && (
                                            <p>DINO ({obj.original_label || obj.label}) confidence {obj.detection_confidence.toFixed(4)}
                                                {Number.isFinite(obj.clip_similarity) && ` · CLIP (${obj.label}) cosine ${obj.clip_similarity.toFixed(4)}`}
                                            </p>
                                        )}
                                    </article>
                                ))}
                            </div>
                        </section>
                    )}
                    {summary && (
                        <section className="results-section">
                            {online ? <h2>Online Products</h2> : (
                                <div className="section-heading">
                                    <h2>Similar Products</h2>
                                    <span id="result-count">{count}{objects.length > 0 &&
                                        ` across ${objects.length} detected object${objects.length === 1 ? "" : "s"}`}</span>
                                </div>
                            )}
                            {groups.map((group, groupIndex) => (
                                <section className="result-group" key={group.object_id ?? "flat"}>
                                    <div className="result-group-heading">
                                        {group.cropped_image && <img src={group.cropped_image} alt={group.label} />}
                                        <div>
                                            <h3>{online ? "Online Matches" : objects.length ?
                                                `Object ${group.object_id}: ${group.label}` : "Similar Products"}</h3>
                                            <p>{group.results.length} {group.results.length === 1 ? "product" : "products"} found</p>
                                        </div>
                                    </div>
                                    {!group.results.length && <p className="no-results">No sufficiently similar products found.</p>}
                                    <div className="results-grid">
                                        {group.results.map((product, index) => {
                                            const name = product.product_name || "Unnamed product";
                                            const photo = <img className="product-image" alt={name} loading="lazy"
                                                src={online && !/^https?:\/\//i.test(product.image_url) ? undefined : product.image_url} />;
                                            return (
                                                <article className="product-card" key={product.product_id ?? index}>
                                                    <span className="rank">#{index + 1}</span>
                                                    {online ? photo : (
                                                        <button type="button" aria-label={`View details for ${name}`}
                                                            onClick={() => openProductDetails(groupIndex, index)}>{photo}</button>
                                                    )}
                                                    <div className="product-details">
                                                        <h3>{name}</h3>
                                                        {online ? (
                                                            <>
                                                                <p className="product-source">{product.source || "Online store"}</p>
                                                                <p className="product-price">{product.price ?? "Price unavailable"}</p>
                                                                {/^https?:\/\//i.test(product.product_url) && (
                                                                    <a className="product-link" href={product.product_url}
                                                                        target="_blank" rel="noopener noreferrer">View Product</a>
                                                                )}
                                                            </>
                                                        ) : renderMatch(product, groupIndex, index)}
                                                    </div>
                                                </article>
                                            );
                                        })}
                                    </div>
                                </section>
                            ))}
                        </section>
                    )}
                    {selected && (
                        <section ref={productDetailsRef} className="information-card product-info">
                            <h2>Product Details</h2>
                            <img className="product-image" src={selected.image_url} alt={selected.product_name} />
                            <h3>{selected.product_name}</h3>
                            <p>Product ID: {selected.product_id}</p>
                            {selected.description && <p>{selected.description}</p>}
                            {renderMatch(selected, selectedGroup, selectedProductIndex)}
                            <button type="button" className="secondary-button" disabled={results.length <= 1} onClick={showPreviousProduct}>Previous</button>
                            <span>{selectedProductIndex + 1} / {results.length} </span>
                            <button type="button" className="secondary-button" disabled={results.length <= 1} onClick={showNextProduct}>Next</button>
                            <button type="button" className="secondary-button" onClick={closeProductDetails}>Close Details</button>
                        </section>
                    )}
                </section>
            </fieldset>
        </form>
    );
}

export default Home;
